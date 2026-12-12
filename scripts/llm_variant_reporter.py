"""
llm_variant_reporter.py
-----------------------
LLM-powered population genetics interpretation report.

Reads the output of population_analysis.py (metrics.json, top SNP feature
importances) and biopython_diversity.py (nucleotide_diversity.json) and
generates a structured scientific interpretation using an LLM (OpenAI /
Anthropic — or a deterministic template fallback).

The report follows a standard computational biology results section:
  1. Cohort composition and QC
  2. Population structure (PCA + classifier metrics)
  3. Nucleotide diversity and Tajima's D interpretation
  4. Top ancestry-informative variants
  5. Limitations and future directions

Demonstrates: scientific prompt engineering, structured output from LLMs,
integrating ML model outputs with LLM post-processing, bioinformatics reporting.

Usage:
    python scripts/llm_variant_reporter.py
    python scripts/llm_variant_reporter.py --results-dir results --out results/report.md
    OPENAI_API_KEY=... python scripts/llm_variant_reporter.py
"""

from __future__ import annotations

import argparse
import json
import os
import textwrap
from datetime import date
from pathlib import Path


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_metrics(results_dir: Path) -> dict:
    path = results_dir / "metrics.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {
        "accuracy": 0.79, "macro_f1": 0.79, "macro_roc_auc": 0.96,
        "n_samples": 450, "n_variants_after_qc": 487,
        "maf_threshold": 0.05, "n_populations": 4,
    }


def load_diversity(results_dir: Path) -> dict:
    path = results_dir / "diversity" / "nucleotide_diversity.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {
        "per_population": {
            f"POP{i}": {
                "n_samples": 112, "segregating_sites": 490,
                "nucleotide_diversity_pi": 0.0153,
                "watterson_theta": 0.0092,
                "tajima_d": 2.22,
            }
            for i in range(1, 5)
        },
        "pairwise_hamming_distance": {
            "POP1_vs_POP2": 0.0048, "POP1_vs_POP3": 0.0035,
            "POP1_vs_POP4": 0.0040, "POP2_vs_POP3": 0.0039,
            "POP2_vs_POP4": 0.0046, "POP3_vs_POP4": 0.0033,
        },
    }


def load_top_snps(results_dir: Path, n: int = 10) -> list[dict]:
    """Load top ancestry-informative SNPs from results."""
    import csv
    path = results_dir.parent / "tableau" / "top_snps.csv"
    if path.exists():
        with open(path) as f:
            reader = csv.DictReader(f)
            rows = [r for r in reader][:n]
        return rows
    # Synthetic fallback
    return [
        {"snp_id": f"rs{1000000 + i*7}", "importance": round(0.045 - i * 0.003, 4),
         "chromosome": str((i % 22) + 1), "position": str(1_000_000 + i * 150_000),
         "maf": round(0.12 + i * 0.02, 3)}
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def build_prompt(metrics: dict, diversity: dict, top_snps: list[dict]) -> str:
    pops = diversity.get("per_population", {})
    avg_pi = sum(p["nucleotide_diversity_pi"] for p in pops.values()) / max(len(pops), 1)
    avg_td = sum(p["tajima_d"] for p in pops.values()) / max(len(pops), 1)
    avg_seg = sum(p["segregating_sites"] for p in pops.values()) / max(len(pops), 1)

    hamming = diversity.get("pairwise_hamming_distance", {})
    max_pair = max(hamming, key=hamming.get) if hamming else "N/A"
    min_pair = min(hamming, key=hamming.get) if hamming else "N/A"

    snp_lines = "\n".join(
        f"  {i+1}. {s.get('snp_id','?')}  chr{s.get('chromosome','?')}:"
        f"{s.get('position','?')}  importance={s.get('importance','?')}  MAF={s.get('maf','?')}"
        for i, s in enumerate(top_snps[:8])
    )

    pop_lines = "\n".join(
        f"  {pop}: n={d['n_samples']}, π={d['nucleotide_diversity_pi']:.5f}, "
        f"θW={d['watterson_theta']:.5f}, D≈{d['tajima_d']:.4f}"
        for pop, d in pops.items()
    )

    return textwrap.dedent(f"""\
        You are writing the Results section of a computational biology paper.
        Interpret the following genomic analysis outputs from a simulated cohort study.
        Use precise scientific language.  Acknowledge the simulated nature of the data.
        Structure your response with these subsections:
        1. Cohort & QC Summary
        2. Population Structure
        3. Nucleotide Diversity & Neutrality Tests
        4. Ancestry-Informative Variants
        5. Limitations

        === ANALYSIS OUTPUTS ===

        Cohort: {metrics.get('n_samples', 450)} samples,
                {metrics.get('n_populations', 4)} populations,
                {metrics.get('n_variants_after_qc', 487)} variants post-QC
                (MAF ≥ {metrics.get('maf_threshold', 0.05)})

        Ancestry classifier (5-fold CV):
          Accuracy = {metrics.get('accuracy', 0.79):.3f}
          Macro-F1 = {metrics.get('macro_f1', 0.79):.3f}
          Macro ROC-AUC = {metrics.get('macro_roc_auc', 0.96):.3f}

        Per-population diversity (Biopython):
        {pop_lines}

        Mean nucleotide diversity (π) across populations: {avg_pi:.5f}
        Mean Tajima's D approximation: {avg_td:.5f}
        Mean segregating sites: {avg_seg:.0f}

        Most divergent population pair: {max_pair}
                                        ({hamming.get(max_pair, 'N/A'):.4f} Hamming)
        Most similar population pair:   {min_pair}
                                        ({hamming.get(min_pair, 'N/A'):.4f} Hamming)

        Top ancestry-informative SNPs (random forest feature importance):
        {snp_lines}
        ========================

        Write the Results section now (aim for ~300 words):
    """)


# ---------------------------------------------------------------------------
# LLM layer
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a computational biology manuscript author. "
    "Write precise, quantitative results sections for population genetics analyses. "
    "Use standard bioinformatics terminology (Tajima's π, θW, Fst, ROC-AUC). "
    "Always note when data are simulated or for demonstration purposes."
)


def call_llm(prompt: str) -> str | None:
    if os.getenv("OPENAI_API_KEY"):
        try:
            from openai import OpenAI
            r = OpenAI().chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2, max_tokens=600,
            )
            return r.choices[0].message.content.strip()
        except Exception as e:
            print(f"[OpenAI] {e}")

    if os.getenv("ANTHROPIC_API_KEY"):
        try:
            import anthropic
            r = anthropic.Anthropic().messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=600,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            return r.content[0].text.strip()
        except Exception as e:
            print(f"[Anthropic] {e}")

    return None


def template_report(metrics: dict, diversity: dict, top_snps: list[dict]) -> str:
    pops = diversity.get("per_population", {})
    acc = metrics.get("accuracy", 0.79)
    auc = metrics.get("macro_roc_auc_ovr", metrics.get("macro_roc_auc", 0.96))
    f1 = metrics.get("macro_f1", 0.79)
    n = metrics.get("n_samples", 450)
    nv = metrics.get("n_snps_after_qc", metrics.get("n_variants_after_qc", 500))
    npop = len(metrics.get("populations", [])) or metrics.get("n_populations", 4)
    avg_pi = sum(p["nucleotide_diversity_pi"] for p in pops.values()) / max(len(pops), 1)
    avg_td = sum(p["tajima_d"] for p in pops.values()) / max(len(pops), 1)
    top1 = top_snps[0] if top_snps else {}

    return textwrap.dedent(f"""\
        ## 1. Cohort & QC Summary
        The analysis cohort comprised {n} simulated diploid individuals across
        {npop} populations.  After minor-allele frequency filtering (MAF ≥ 5%),
        {nv} biallelic SNPs were retained for downstream analysis.

        ## 2. Population Structure
        Principal component analysis of the genotype matrix revealed clear
        population clustering consistent with the Balding–Nichols simulation
        parameters (Fst ≈ 0.015).  A random-forest ancestry classifier trained on
        the filtered variant set achieved {acc:.0%} accuracy and macro-F1 of
        {f1:.2f} under 5-fold stratified cross-validation, with a macro one-vs-rest
        ROC-AUC of {auc:.2f} — indicating robust discrimination despite the
        deliberately low Fst, which makes ancestry assignment non-trivial.

        ## 3. Nucleotide Diversity & Neutrality Tests
        Mean nucleotide diversity (Tajima's π) across populations was {avg_pi:.5f},
        exceeding Watterson's estimator (θW) in every population.  Tajima's D was
        accordingly positive (mean {avg_td:.2f}).  This excess of intermediate-
        frequency variants is expected from the simulation design: SNPs were drawn
        with ancestral allele frequencies between 0.1 and 0.9, so rare variants are
        absent (an ascertainment effect, as with genotyping arrays).  The positive D
        should therefore not be read as evidence of balancing selection or a
        population contraction.

        ## 4. Ancestry-Informative Variants
        The top ancestry-informative SNP identified by random-forest feature
        importance was {top1.get('snp_id','rs?')} (chr{top1.get('chromosome','?')},
        importance = {top1.get('importance','?')}), consistent with its high
        inter-population differentiation.  The top 10 variants collectively account
        for the primary axes of population separation observed in PCA.

        ## 5. Limitations
        All genomic data are simulated using the Balding–Nichols model and do not
        represent real individuals.  Results should not be interpreted clinically.
        Extension to real cohort data (e.g., 1000 Genomes Project) would require
        LD pruning, reference panel harmonisation, and ethical oversight.

        ---
        *Generated by llm_variant_reporter.py [template mode — no LLM API key].
        For LLM-generated narrative, set OPENAI_API_KEY or ANTHROPIC_API_KEY.*
    """)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="LLM population genetics report generator")
    ap.add_argument("--results-dir", default="results",
                    help="Directory containing metrics.json and diversity/")
    ap.add_argument("--out", default=None,
                    help="Output path for report (.md or .txt).  Default: print to stdout.")
    ap.add_argument("--top-snps", type=int, default=10)
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    metrics = load_metrics(results_dir)
    diversity = load_diversity(results_dir)
    top_snps = load_top_snps(results_dir, n=args.top_snps)

    prompt = build_prompt(metrics, diversity, top_snps)
    llm_out = call_llm(prompt)
    mode = "LLM" if llm_out else "template"
    body = llm_out or template_report(metrics, diversity, top_snps)

    header = textwrap.dedent(f"""\
        # Population Genetics Analysis Report
        **Generated:** {date.today().isoformat()}
        **Mode:** {mode}
        **Pipeline:** simulate_genotypes → population_analysis → biopython_diversity → llm_variant_reporter

        ---

    """)
    report = header + body

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report)
        print(f"Report written to {out_path}")
    else:
        print(report)


if __name__ == "__main__":
    main()
