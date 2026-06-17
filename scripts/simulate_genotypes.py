"""
simulate_genotypes.py
---------------------
Simulate a population-structured genotype matrix (a stand-in for a real cohort VCF)
so the downstream analysis runs end-to-end offline. Uses the Balding-Nichols model:
an ancestral allele frequency p per SNP, then population-specific frequencies drawn
from Beta with divergence controlled by Fst. Higher Fst -> more separable populations.

Outputs:
  data/genotypes.csv   (samples x SNPs, values 0/1/2 = alt-allele dosage)
  data/samples.csv     (sample_id, population)
  data/cohort.vcf      (minimal VCF for authenticity / tool interop)

Real-data swap-in: replace this with a VCF from the upstream NGS workflow
(workflow/Snakefile) and load it with scikit-allel or pysam.

Usage:
    python scripts/simulate_genotypes.py --samples 400 --snps 800 --pops 4 --fst 0.12
"""
import argparse, os
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=450)
    ap.add_argument("--snps", type=int, default=500)
    ap.add_argument("--pops", type=int, default=4)
    ap.add_argument("--fst", type=float, default=0.015)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    anc = rng.uniform(0.1, 0.9, a.snps)                 # ancestral allele freq per SNP
    c = (1 - a.fst) / a.fst
    # population-specific frequencies
    pop_freq = np.array([rng.beta(anc * c, (1 - anc) * c) for _ in range(a.pops)])  # (pops, snps)

    labels = rng.integers(0, a.pops, a.samples)
    G = np.zeros((a.samples, a.snps), dtype=int)
    for i, pop in enumerate(labels):
        G[i] = rng.binomial(2, pop_freq[pop])           # diploid dosage 0/1/2

    pop_names = [f"POP{c+1}" for c in range(a.pops)]
    samples = pd.DataFrame({"sample_id": [f"S{i:04d}" for i in range(a.samples)],
                            "population": [pop_names[p] for p in labels]})
    snp_ids = [f"rs{1000+j}" for j in range(a.snps)]
    pd.DataFrame(G, columns=snp_ids).to_csv(f"{a.out}/genotypes.csv", index=False)
    samples.to_csv(f"{a.out}/samples.csv", index=False)

    # minimal VCF
    with open(f"{a.out}/cohort.vcf", "w") as fh:
        fh.write("##fileformat=VCFv4.2\n")
        fh.write('##INFO=<ID=AF,Number=A,Type=Float,Description="Allele Frequency">\n')
        fh.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        fh.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" +
                 "\t".join(samples.sample_id) + "\n")
        gt_map = {0: "0/0", 1: "0/1", 2: "1/1"}
        for j, snp in enumerate(snp_ids):
            af = G[:, j].mean() / 2
            gts = "\t".join(gt_map[v] for v in G[:, j])
            fh.write(f"1\t{1000+j}\t{snp}\tA\tG\t60\tPASS\tAF={af:.3f}\tGT\t{gts}\n")

    print(f"Wrote {a.samples} samples x {a.snps} SNPs across {a.pops} populations "
          f"(Fst={a.fst}) -> {a.out}/genotypes.csv, samples.csv, cohort.vcf")


if __name__ == "__main__":
    main()
