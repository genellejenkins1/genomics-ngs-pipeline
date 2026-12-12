"""
summarize_vcf.py
----------------
Summarize the workflow's filtered cohort VCF: per-sample read QC (from fastp JSON),
variant counts (PASS vs filtered), and, when a truth table is supplied, per-sample
recall and precision of PASS SNP calls against the planted variants.

Standard library only, so it runs anywhere Snakemake runs.
"""
import argparse
import gzip
import json
import os


def read_vcf(path):
    samples, records = [], []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("##"):
                continue
            f = line.rstrip("\n").split("\t")
            if line.startswith("#CHROM"):
                samples = f[9:]
                continue
            fmt = f[8].split(":")
            gi = fmt.index("GT")
            gts = {}
            for s, v in zip(samples, f[9:]):
                gt = v.split(":")[gi].replace("|", "/")
                gts[s] = None if "." in gt else sum(int(x) > 0 for x in gt.split("/"))
            records.append({"pos": int(f[1]), "ref": f[3], "alt": f[4],
                            "filter": f[6], "gts": gts})
    return samples, records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vcf", required=True)
    ap.add_argument("--qc", nargs="*", default=[])
    ap.add_argument("--truth", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    samples, recs = read_vcf(a.vcf)
    snps = [r for r in recs if len(r["ref"]) == 1 and len(r["alt"]) == 1]
    passing = [r for r in snps if r["filter"] in ("PASS", ".")]

    truth = {}
    if a.truth and os.path.exists(a.truth):
        with open(a.truth) as fh:
            next(fh)
            for line in fh:
                s, pos, ref, alt, gt = line.split("\t")
                truth.setdefault(s, {})[int(pos)] = (alt, int(gt))

    qc = {}
    for path in a.qc:
        s = os.path.basename(path).split(".")[0]
        d = json.load(open(path))
        qc[s] = (d["summary"]["before_filtering"]["total_reads"],
                 d["summary"]["after_filtering"]["q30_rate"])

    rows = []
    for s in samples:
        called = {r["pos"]: (r["alt"], r["gts"][s]) for r in passing if r["gts"].get(s)}
        row = {"sample": s,
               "reads_before_qc": qc.get(s, ("", ""))[0],
               "q30_rate_after_qc": qc.get(s, ("", ""))[1],
               "pass_snp_calls": len(called)}
        if s in truth:
            t = truth[s]
            tp = sum(1 for p, (alt, _) in called.items() if p in t and t[p][0] == alt)
            gt_ok = sum(1 for p, (alt, g) in called.items() if p in t and t[p] == (alt, g))
            row.update({"truth_snps": len(t), "recall": round(tp / len(t), 4) if t else "",
                        "precision": round(tp / len(called), 4) if called else "",
                        "genotype_concordance": round(gt_ok / tp, 4) if tp else ""})
        rows.append(row)

    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(a.out, "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
    print(f"{len(snps)} SNP records ({len(passing)} PASS) across {len(samples)} samples -> {a.out}")
    for r in rows:
        print("  " + ", ".join(f"{k}={v}" for k, v in r.items()))


if __name__ == "__main__":
    main()
