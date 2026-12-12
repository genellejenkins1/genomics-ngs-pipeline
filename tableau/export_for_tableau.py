"""
export_for_tableau.py
---------------------
Exports three Tableau-ready CSVs from the Genomics-NGS-Pipeline analysis outputs,
plus a pre-built workbook (genomics_dashboard.twb).

Outputs (written to the tableau/ directory):
  population_diversity.csv  — per-population pi, theta, Tajima's D, sample counts
  pairwise_distances.csv    — pairwise Hamming distances between populations
  pca_coordinates.csv       — per-sample PCA coordinates + population label
  top_snps.csv              — top ancestry-informative SNPs with importance scores

Usage:
    # Run the upstream pipeline first:
    python scripts/simulate_genotypes.py
    python scripts/biopython_diversity.py
    python scripts/population_analysis.py --out results

    # Then export for Tableau:
    python tableau/export_for_tableau.py
    python tableau/export_for_tableau.py --results results --out tableau/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_diversity(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = results_dir / "diversity" / "nucleotide_diversity.json"
    if path.exists():
        with open(path) as f:
            raw = json.load(f)
        pops = []
        for pop, d in raw.get("per_population", {}).items():
            pops.append({
                "population": pop,
                "n_samples": d["n_samples"],
                "segregating_sites": d["segregating_sites"],
                "nucleotide_diversity_pi": d["nucleotide_diversity_pi"],
                "watterson_theta": d["watterson_theta"],
                "tajima_d": d["tajima_d"],
                # Column name kept for the workbook; values are the sign of Tajima's D
                "pi_gt_theta": d["tajima_d_interpretation"],
            })
        pops_df = pd.DataFrame(pops)

        pairs = []
        for pair, dist in raw.get("pairwise_hamming_distance", {}).items():
            pop_a, pop_b = pair.split("_vs_")
            pairs.append({
                "population_a": pop_a, "population_b": pop_b,
                "hamming_distance": dist,
                "similarity_pct": round((1 - dist) * 100, 2),
                "pair_label": f"{pop_a} vs {pop_b}",
            })
        pairs_df = pd.DataFrame(pairs)
    else:
        raise FileNotFoundError(f"{path} not found. Run scripts/biopython_diversity.py first.")
    return pops_df, pairs_df


def load_pca_coords(results_dir: Path, data_dir: Path) -> pd.DataFrame:
    """Reconstruct PCA coordinates from the genotype matrix (or load samples.csv)."""
    samples_path = data_dir / "samples.csv"
    geno_path = data_dir / "genotypes.csv"

    if samples_path.exists() and geno_path.exists():
        samples = pd.read_csv(samples_path)
        geno = pd.read_csv(geno_path, index_col=None, header=0)
        # Run PCA on the genotype matrix
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        X = geno.values.astype(float)
        X_scaled = StandardScaler().fit_transform(X)
        pca = PCA(n_components=min(5, X.shape[1]))
        coords = pca.fit_transform(X_scaled)
        df = pd.DataFrame(coords, columns=[f"PC{i+1}" for i in range(coords.shape[1])])
        df["sample_id"] = samples["sample_id"].values if "sample_id" in samples.columns \
            else [f"S{i:04d}" for i in range(len(df))]
        df["population"] = samples["population"].values if "population" in samples.columns \
            else "UNK"
        variance_explained = pca.explained_variance_ratio_
        # Note: PCA here is on all simulated SNPs (no MAF filter); scripts/population_analysis.py
        # runs PCA after QC. Both are on the same simulated cohort.
        df["pc1_variance_pct"] = round(variance_explained[0] * 100, 2)
        df["pc2_variance_pct"] = round(variance_explained[1] * 100, 2)
        return df

    raise FileNotFoundError(f"{samples_path} / {geno_path} not found. Run scripts/simulate_genotypes.py first.")


def load_top_snps(results_dir: Path, n: int = 20) -> pd.DataFrame:
    path = results_dir / "top_snps.csv"
    if path.exists():
        return pd.read_csv(path).head(n)
    raise FileNotFoundError(f"{path} not found. Run scripts/population_analysis.py first.")


def load_metrics(results_dir: Path) -> dict:
    path = results_dir / "metrics.json"
    if path.exists():
        with open(path) as f:
            raw = json.load(f)
        # Normalise key names so downstream code is consistent
        raw.setdefault("macro_roc_auc", raw.get("macro_roc_auc_ovr"))
        raw.setdefault("n_variants_after_qc", raw.get("n_snps_after_qc"))
        raw.setdefault("n_populations", len(raw.get("populations", [])))
        return raw
    raise FileNotFoundError(f"{path} not found. Run scripts/population_analysis.py first.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Export Tableau-ready CSVs from Genomics pipeline")
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="tableau")
    args = ap.parse_args()

    results_dir = Path(args.results)
    data_dir = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = load_metrics(results_dir)
    auc_key = next((k for k in metrics if "roc_auc" in k), "macro_roc_auc")
    print(f"Classifier: accuracy={metrics.get('accuracy','?')}, ROC-AUC={metrics.get(auc_key,'?')}")

    diversity_df, pairs_df = load_diversity(results_dir)
    diversity_df.to_csv(out_dir / "population_diversity.csv", index=False)
    print(f"  population_diversity.csv     ({len(diversity_df)} populations)")

    pairs_df.to_csv(out_dir / "pairwise_distances.csv", index=False)
    print(f"  pairwise_distances.csv       ({len(pairs_df)} pairs)")

    pca_df = load_pca_coords(results_dir, data_dir)
    pca_df.to_csv(out_dir / "pca_coordinates.csv", index=False)
    print(f"  pca_coordinates.csv          ({len(pca_df)} samples)")

    snps_df = load_top_snps(results_dir)
    snps_df.to_csv(out_dir / "top_snps.csv", index=False)
    print(f"  top_snps.csv                 ({len(snps_df)} SNPs)")

    # Write a metrics summary row for KPI tiles
    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(out_dir / "classifier_metrics.csv", index=False)
    print(f"  classifier_metrics.csv       (1 row)")

    print(f"\nAll exports written to {out_dir.resolve()}")
    print("Open tableau/genomics_dashboard.twb in Tableau Public to visualise.")


if __name__ == "__main__":
    main()
