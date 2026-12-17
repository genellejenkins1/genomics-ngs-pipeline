"""
biopython_diversity.py
----------------------
Population-level nucleotide diversity analysis using Biopython.

Reads the cohort VCF produced by simulate_genotypes.py and computes, per population,
from diploid allele counts (2n chromosomes; phase-independent):
  - Nucleotide diversity pi (mean pairwise differences)
  - Watterson's theta_W = S / a1
  - Tajima's D (Tajima 1989), with the standard variance constants
  - Per-population consensus FASTA (Biopython Seq / SeqRecord / SeqIO)
  - Pairwise Hamming distances between population consensus sequences

Note on interpretation: the simulated SNPs are drawn from a Balding-Nichols /
uniform ancestral frequency spectrum, not a coalescent, and only polymorphic
sites are kept. Ascertained SNP panels like this have an excess of
intermediate-frequency variants, so Tajima's D comes out strongly positive.
That is an ascertainment artifact, not evidence of selection or demography.
Here D demonstrates the computation; real inference needs full sequence data.

This mirrors the sequence-level analysis applied to phage/plasmid genomic
data in the UMD horizontal gene transfer pipeline.

Usage:
    pip install biopython
    python scripts/biopython_diversity.py \
        --vcf data/cohort.vcf \
        --samples data/samples.csv \
        --out results/diversity

Output:
    results/diversity/
        nucleotide_diversity.json   per-population pi, theta_W, Tajima's D, S
        consensus_sequences.fasta   one consensus seq per population
        diversity_report.txt        human-readable summary
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord


# ---------------------------------------------------------------------------
# VCF parsing
# ---------------------------------------------------------------------------

def parse_vcf(vcf_path: str):
    """
    Parse a VCFv4.x file into a genotype matrix.

    Returns
    -------
    positions : list[tuple[str, int, str, str]]
        (CHROM, POS, REF, ALT) for each variant
    samples : list[str]
        sample IDs in column order
    geno : np.ndarray, shape (n_variants, n_samples)
        ALT allele dosage (0, 1, or 2); missing encoded as -1
    """
    positions, samples, rows = [], [], []

    with open(vcf_path) as fh:
        for line in fh:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                samples = line.strip().split("\t")[9:]
                continue
            parts = line.strip().split("\t")
            chrom, pos, _id, ref, alt = parts[0], int(parts[1]), parts[2], parts[3], parts[4]
            fmt = parts[8].split(":")
            gt_idx = fmt.index("GT")
            dosages = []
            for samp_field in parts[9:]:
                gt = samp_field.split(":")[gt_idx]
                alleles = gt.replace("|", "/").split("/")
                try:
                    dosages.append(sum(int(a) for a in alleles))
                except ValueError:
                    dosages.append(-1)
            positions.append((chrom, pos, ref, alt))
            rows.append(dosages)

    geno = np.array(rows, dtype=np.int8)
    return positions, samples, geno


# ---------------------------------------------------------------------------
# Sequence reconstruction
# ---------------------------------------------------------------------------

def reconstruct_sequences(positions, samples, geno, chrom_len=10_000):
    """
    Build a simple linear haplotype string for each sample by substituting
    ALT bases at variant positions into a reference of all 'A's.

    Returns a dict {sample_id: Seq}.
    """
    ref_seq = list("A" * chrom_len)
    seqs = {}
    for s_idx, sample in enumerate(samples):
        seq = ref_seq.copy()
        for v_idx, (chrom, pos, ref, alt) in enumerate(positions):
            if pos >= chrom_len:
                continue
            if geno[v_idx, s_idx] > 0:
                seq[pos] = alt[0]
        seqs[sample] = Seq("".join(seq))
    return seqs


# ---------------------------------------------------------------------------
# Diversity statistics (from allele counts)
# ---------------------------------------------------------------------------

def allele_counts(geno: np.ndarray):
    """
    geno: (n_variants, n_samples) ALT dosages in {0,1,2}; -1 = missing.
    Returns (k, m): ALT allele count and number of called chromosomes per site.
    """
    called = geno >= 0
    k = np.where(called, geno, 0).sum(axis=1).astype(float)
    m = 2.0 * called.sum(axis=1)
    return k, m


def nucleotide_diversity_total(k: np.ndarray, m: np.ndarray) -> float:
    """
    Tajima's pi summed over sites: mean number of pairwise differences between
    two chromosomes. Per site: k(m-k) / C(m, 2).
    """
    ok = m >= 2
    return float(np.sum(k[ok] * (m[ok] - k[ok]) / (m[ok] * (m[ok] - 1) / 2)))


def segregating_sites(k: np.ndarray, m: np.ndarray) -> int:
    return int(np.sum((k > 0) & (k < m)))


def harmonic(n: int) -> tuple[float, float]:
    i = np.arange(1, n)
    return float(np.sum(1.0 / i)), float(np.sum(1.0 / i**2))


def watterson_theta_total(n: int, S: int) -> float:
    """theta_W = S / a1, with a1 = sum_{i=1}^{n-1} 1/i (n = chromosomes)."""
    if n < 2:
        return 0.0
    a1, _ = harmonic(n)
    return S / a1


def tajimas_d(n: int, S: int, pi_total: float) -> float | None:
    """
    Tajima's D (Tajima 1989): (pi - S/a1) / sqrt(e1*S + e2*S*(S-1)).
    n = number of chromosomes sampled. Returns None if undefined (S = 0 or n < 4).
    """
    if n < 4 or S == 0:
        return None
    a1, a2 = harmonic(n)
    b1 = (n + 1) / (3 * (n - 1))
    b2 = 2 * (n**2 + n + 3) / (9 * n * (n - 1))
    c1 = b1 - 1 / a1
    c2 = b2 - (n + 2) / (a1 * n) + a2 / a1**2
    e1 = c1 / a1
    e2 = c2 / (a1**2 + a2)
    return (pi_total - S / a1) / float(np.sqrt(e1 * S + e2 * S * (S - 1)))


def interpret_tajima_d(d: float | None) -> str:
    """Plain-language label for the sign of D (|D| < 1 treated as roughly neutral)."""
    if d is None:
        return "Undefined"
    if d > 1:
        return "D > 0: excess intermediate-frequency variants"
    if d < -1:
        return "D < 0: excess rare variants"
    return "D near 0: consistent with neutral spectrum"


def population_consensus(seqs: list[Seq]) -> Seq:
    """Majority-vote consensus sequence for a set of Seq objects."""
    if not seqs:
        return Seq("")
    L = len(seqs[0])
    result = []
    for i in range(L):
        counts: dict[str, int] = defaultdict(int)
        for s in seqs:
            counts[str(s)[i]] += 1
        result.append(max(counts, key=counts.get))
    return Seq("".join(result))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vcf", default="data/cohort.vcf")
    ap.add_argument("--samples", default="data/samples.csv")
    ap.add_argument("--out", default="results/diversity")
    ap.add_argument("--chrom-len", type=int, default=10_000,
                    help="Reference chromosome length for sequence reconstruction")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    print(f"Parsing VCF: {args.vcf}")
    positions, samples, geno = parse_vcf(args.vcf)
    n_variants, n_samples = geno.shape
    print(f"  {n_variants} variants × {n_samples} samples")

    sample_meta = pd.read_csv(args.samples).set_index("sample_id")
    populations = sorted(sample_meta["population"].unique())
    print(f"  Populations: {populations}")

    print("Reconstructing per-sample sequences as Biopython Seq objects (for consensus FASTA)...")
    all_seqs = reconstruct_sequences(positions, samples, geno, args.chrom_len)

    # Group by population
    pop_seqs: dict[str, list[Seq]] = {p: [] for p in populations}
    for sid, seq in all_seqs.items():
        pop = sample_meta.loc[sid, "population"] if sid in sample_meta.index else None
        if pop:
            pop_seqs[pop].append(seq)

    # Compute per-population diversity stats from allele counts
    sample_index = {sid: i for i, sid in enumerate(samples)}
    diversity = {}
    for pop in populations:
        cols = [sample_index[s] for s in sample_meta.index[sample_meta["population"] == pop]
                if s in sample_index]
        k, m = allele_counts(geno[:, cols])
        n_chrom = 2 * len(cols)
        S = segregating_sites(k, m)
        pi_tot = nucleotide_diversity_total(k, m)
        theta_tot = watterson_theta_total(n_chrom, S)
        d = tajimas_d(n_chrom, S, pi_tot)
        diversity[pop] = {
            "n_samples": len(cols),
            "n_chromosomes": n_chrom,
            "segregating_sites": S,
            # per analysed variant site (the VCF holds variant sites only)
            "nucleotide_diversity_pi": round(pi_tot / n_variants, 6),
            "watterson_theta": round(theta_tot / n_variants, 6),
            "tajima_d": round(d, 4) if d is not None else None,
            "tajima_d_interpretation": interpret_tajima_d(d),
        }
        print(f"  {pop}: n={len(cols)} ({n_chrom} chromosomes), S={S}, "
              f"pi/site={pi_tot / n_variants:.4f}, thetaW/site={theta_tot / n_variants:.4f}, "
              f"D={d if d is None else round(d, 3)}")

    # Export per-population consensus FASTA using Bio.SeqIO
    fasta_path = Path(args.out) / "consensus_sequences.fasta"
    records = []
    for pop in populations:
        seqs = pop_seqs[pop]
        if not seqs:
            continue
        consensus = population_consensus(seqs)
        rec = SeqRecord(
            consensus,
            id=pop,
            name=pop,
            description=f"Majority-vote consensus | n={len(seqs)} samples | "
                        f"pi={diversity[pop]['nucleotide_diversity_pi']:.4f}",
        )
        records.append(rec)

    SeqIO.write(records, str(fasta_path), "fasta")
    print(f"\nConsensus FASTA written: {fasta_path}  ({len(records)} sequences)")

    # Pairwise Hamming distances between population consensus sequences
    hamming = {}
    pop_list = [p for p in populations if pop_seqs[p]]
    for i, p1 in enumerate(pop_list):
        for p2 in pop_list[i + 1:]:
            s1 = str(population_consensus(pop_seqs[p1]))
            s2 = str(population_consensus(pop_seqs[p2]))
            dist = sum(a != b for a, b in zip(s1, s2)) / len(s1)
            hamming[f"{p1}_vs_{p2}"] = round(dist, 6)

    # Save JSON
    json_path = Path(args.out) / "nucleotide_diversity.json"
    output = {"per_population": diversity, "pairwise_hamming_distance": hamming}
    with open(json_path, "w") as fh:
        json.dump(output, fh, indent=2)
    print(f"Diversity metrics written: {json_path}")

    # Human-readable report
    report_path = Path(args.out) / "diversity_report.txt"
    with open(report_path, "w") as fh:
        fh.write("Nucleotide Diversity Report\n")
        fh.write("=" * 50 + "\n\n")
        fh.write(f"VCF:     {args.vcf}\n")
        fh.write(f"Samples: {args.samples}\n")
        fh.write(f"Variants analyzed: {n_variants}\n\n")

        fh.write("Per-population statistics\n")
        fh.write("-" * 40 + "\n")
        for pop, stats in diversity.items():
            fh.write(f"\n{pop} (n={stats['n_samples']})\n")
            fh.write(f"  Segregating sites:       {stats['segregating_sites']}\n")
            fh.write(f"  Nucleotide diversity pi: {stats['nucleotide_diversity_pi']:.6f}\n")
            fh.write(f"  Watterson's theta:       {stats['watterson_theta']:.6f}\n")
            if stats["tajima_d"] is not None:
                fh.write(f"  Tajima's D:              {stats['tajima_d']:.4f}  ({stats['tajima_d_interpretation']})\n")

        fh.write("\nNote: pi and theta_W are per analysed variant site. These SNPs were\n"
                 "simulated from a non-coalescent frequency spectrum and only polymorphic\n"
                 "sites are kept, so D is biased upward (ascertainment). Treat D here as a\n"
                 "demonstration of the computation, not as evidence of selection.\n")
        fh.write("\n\nPairwise Hamming distances (consensus sequences)\n")
        fh.write("-" * 40 + "\n")
        for pair, dist in hamming.items():
            fh.write(f"  {pair}: {dist:.6f}\n")

    print(f"Diversity report written: {report_path}")
    print("\nDone. Run `python scripts/population_analysis.py` for the ML classifier.")


if __name__ == "__main__":
    main()
