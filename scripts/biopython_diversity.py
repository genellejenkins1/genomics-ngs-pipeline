"""
biopython_diversity.py
----------------------
Population-level nucleotide diversity analysis using Biopython.

Reads the cohort VCF produced by simulate_genotypes.py, reconstructs
per-sample haplotype sequences as Biopython Seq objects, then computes:
  - Nucleotide diversity (pi) per population
  - Watterson's theta (a classical neutrality estimator)
  - Tajima's D (Tajima 1989 normalized neutrality test statistic)
  - Per-population consensus FASTA (exported via Bio.SeqIO)
  - Pairwise Hamming distances between population centroids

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
        nucleotide_diversity.json   per-population pi, theta, segregating sites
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
# Diversity statistics
# ---------------------------------------------------------------------------

def nucleotide_diversity(seqs: list[Seq]) -> float:
    """
    Tajima's pi: average pairwise differences per site.
    pi = (2 / n(n-1)) * sum_{i<j} d(i,j) / L
    """
    n = len(seqs)
    if n < 2:
        return 0.0
    L = len(seqs[0])
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += sum(a != b for a, b in zip(str(seqs[i]), str(seqs[j])))
    return total / (L * n * (n - 1) / 2)


def watterson_theta(n_seqs: int, seg_sites: int, seq_len: int) -> float:
    """
    Watterson's estimator: theta_W = S / (a_1 * L)
    where a_1 = sum_{i=1}^{n-1} 1/i (harmonic number).
    """
    if n_seqs < 2 or seq_len == 0:
        return 0.0
    a1 = sum(1 / i for i in range(1, n_seqs))
    return seg_sites / (a1 * seq_len)


def tajimas_d(n_seqs: int, seg_sites: int, pi_per_site: float, seq_len: int):
    """
    Tajima's D (Tajima 1989): normalized difference between the mean number of
    pairwise differences (k = pi * L) and Watterson's estimate (S / a1).

        D = (k - S/a1) / sqrt(e1*S + e2*S*(S-1))

    Returns None when undefined (fewer than 4 sequences or no segregating sites).
    """
    n, S = n_seqs, seg_sites
    if n < 4 or S == 0:
        return None
    a1 = sum(1 / i for i in range(1, n))
    a2 = sum(1 / i**2 for i in range(1, n))
    b1 = (n + 1) / (3 * (n - 1))
    b2 = 2 * (n**2 + n + 3) / (9 * n * (n - 1))
    c1 = b1 - 1 / a1
    c2 = b2 - (n + 2) / (a1 * n) + a2 / a1**2
    e1 = c1 / a1
    e2 = c2 / (a1**2 + a2)
    k = pi_per_site * seq_len
    return (k - S / a1) / (e1 * S + e2 * S * (S - 1)) ** 0.5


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


def segregating_sites(seqs: list[Seq]) -> int:
    if len(seqs) < 2:
        return 0
    L = len(seqs[0])
    return sum(
        len({str(s)[i] for s in seqs}) > 1
        for i in range(L)
    )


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

    print("Reconstructing haplotype sequences via Biopython Seq objects...")
    all_seqs = reconstruct_sequences(positions, samples, geno, args.chrom_len)

    # Group by population
    pop_seqs: dict[str, list[Seq]] = {p: [] for p in populations}
    for sid, seq in all_seqs.items():
        pop = sample_meta.loc[sid, "population"] if sid in sample_meta.index else None
        if pop:
            pop_seqs[pop].append(seq)

    # Compute per-population diversity stats
    diversity = {}
    for pop in populations:
        seqs = pop_seqs[pop]
        n = len(seqs)
        seg = segregating_sites(seqs)
        pi = nucleotide_diversity(seqs)
        theta = watterson_theta(n, seg, args.chrom_len)
        diversity[pop] = {
            "n_samples": n,
            "segregating_sites": seg,
            "nucleotide_diversity_pi": round(pi, 6),
            "watterson_theta": round(theta, 6),
            "tajima_d": (round(td, 4) if (td := tajimas_d(n, seg, pi, args.chrom_len)) is not None else None),
        }
        print(f"  {pop}: n={n}, seg_sites={seg}, pi={pi:.4f}, theta={theta:.4f}, D={diversity[pop]['tajima_d']}")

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
                fh.write(f"  Tajima's D:              {stats['tajima_d']:.4f}\n")

        fh.write("\n\nPairwise Hamming distances (consensus sequences)\n")
        fh.write("-" * 40 + "\n")
        for pair, dist in hamming.items():
            fh.write(f"  {pair}: {dist:.6f}\n")

    print(f"Diversity report written: {report_path}")
    print("\nDone. Run `python scripts/population_analysis.py` for the ML classifier.")


if __name__ == "__main__":
    main()
