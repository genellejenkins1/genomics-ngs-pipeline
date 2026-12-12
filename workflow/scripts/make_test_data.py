"""
make_test_data.py
-----------------
Generate a tiny, fully synthetic test dataset so the upstream Snakemake workflow
(FASTQ -> VCF) can be executed end to end, locally and in CI, in about a minute.

Creates:
  test/reference/genome.fa            random 20 kb reference contig
  test/reads/{sample}_R{1,2}.fastq.gz paired-end 100 bp reads (~30x), with
                                      planted SNPs (het/hom) and sequencing errors
  test/truth_snps.tsv                 the planted variants (for checking recall)
  config/samples.tsv                  sample sheet consumed by the Snakefile

Usage:
    python workflow/scripts/make_test_data.py --out test --samples 3 --seed 7
"""
import argparse
import gzip
import os
import random

COMP = str.maketrans("ACGT", "TGCA")


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


def mutate(base: str, rng: random.Random) -> str:
    return rng.choice([b for b in "ACGT" if b != base])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="test")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--length", type=int, default=20_000)
    ap.add_argument("--n-snps", type=int, default=40)
    ap.add_argument("--coverage", type=float, default=30.0)
    ap.add_argument("--read-len", type=int, default=100)
    ap.add_argument("--insert", type=int, default=300)
    ap.add_argument("--error", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sheet", default="config/samples.tsv")
    a = ap.parse_args()
    rng = random.Random(a.seed)

    os.makedirs(f"{a.out}/reference", exist_ok=True)
    os.makedirs(f"{a.out}/reads", exist_ok=True)
    os.makedirs(os.path.dirname(a.sheet) or ".", exist_ok=True)

    ref = "".join(rng.choice("ACGT") for _ in range(a.length))
    with open(f"{a.out}/reference/genome.fa", "w") as fh:
        fh.write(">chr1\n")
        for i in range(0, len(ref), 60):
            fh.write(ref[i:i + 60] + "\n")

    # Plant SNPs away from contig ends; each sample gets a genotype 0/1/2 per SNP.
    positions = sorted(rng.sample(range(500, a.length - 500), a.n_snps))
    alts = {p: mutate(ref[p], rng) for p in positions}
    samples = [f"S{i + 1:04d}" for i in range(a.samples)]
    truth = []
    with open(a.sheet, "w") as sheet:
        sheet.write("sample\tr1\tr2\n")
        for s in samples:
            hap = [list(ref), list(ref)]
            for p in positions:
                gt = rng.choice([0, 1, 1, 2])          # enrich for variable sites
                for h in range(gt):
                    hap[h][p] = alts[p]
                if gt:
                    truth.append((s, p + 1, ref[p], alts[p], gt))
            hap = ["".join(h) for h in hap]

            n_pairs = int(a.coverage * a.length / (2 * a.read_len))
            r1p, r2p = f"{a.out}/reads/{s}_R1.fastq.gz", f"{a.out}/reads/{s}_R2.fastq.gz"
            with gzip.open(r1p, "wt") as f1, gzip.open(r2p, "wt") as f2:
                for i in range(n_pairs):
                    h = hap[rng.randrange(2)]
                    ins = max(a.read_len, int(rng.gauss(a.insert, 30)))
                    start = rng.randrange(0, a.length - ins)
                    frag = h[start:start + ins]
                    reads = [frag[:a.read_len], revcomp(frag[-a.read_len:])]
                    if rng.random() < 0.5:
                        reads.reverse()
                    out = []
                    for r in reads:
                        r = "".join(mutate(b, rng) if rng.random() < a.error else b for b in r)
                        out.append(r)
                    qual = "I" * a.read_len
                    f1.write(f"@{s}_{i}/1\n{out[0]}\n+\n{qual}\n")
                    f2.write(f"@{s}_{i}/2\n{out[1]}\n+\n{qual}\n")
            sheet.write(f"{s}\t{r1p}\t{r2p}\n")

    with open(f"{a.out}/truth_snps.tsv", "w") as fh:
        fh.write("sample\tpos\tref\talt\tgt\n")
        for row in truth:
            fh.write("\t".join(map(str, row)) + "\n")
    print(f"Wrote {a.length:,} bp reference, {len(samples)} samples, "
          f"{len(positions)} SNP sites ({len(truth)} sample-level variant calls) -> {a.out}/")


if __name__ == "__main__":
    main()
