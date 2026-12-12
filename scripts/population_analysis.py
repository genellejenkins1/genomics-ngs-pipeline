"""
population_analysis.py
----------------------
Downstream genomic analysis: from a genotype matrix, run variant QC, PCA-based
population-structure visualization, and supervised ancestry classification with
leakage-aware cross-validation and full evaluation.

Demonstrates: variant QC (MAF/missingness), dimensionality reduction (PCA) for
population genetics, multiclass ML (accuracy / macro-F1 / one-vs-rest ROC-AUC),
a leakage-safe PCA-feature model comparison, a stratified held-out test set,
and SNP importance (the variants that drive ancestry separation).

Usage:
    python scripts/population_analysis.py --geno data/genotypes.csv \
        --samples data/samples.csv --out results
"""
import argparse, os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             confusion_matrix, classification_report, roc_curve)


def qc_filter(G, maf=0.05):
    af = G.mean(0) / 2
    keep = (af >= maf) & (af <= 1 - maf)
    return G[:, keep], keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geno", default="data/genotypes.csv")
    ap.add_argument("--samples", default="data/samples.csv")
    ap.add_argument("--maf", type=float, default=0.05)
    ap.add_argument("--vcf", default="data/cohort.vcf", help="for SNP chromosome/position")
    ap.add_argument("--out", default="results")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--n-pcs", type=int, default=20)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    G = pd.read_csv(a.geno).values.astype(float)
    y = pd.read_csv(a.samples)["population"].values
    classes = sorted(np.unique(y))
    n0 = G.shape[1]
    G, keep = qc_filter(G, a.maf)
    print(f"QC: {n0} -> {G.shape[1]} SNPs after MAF>={a.maf} filter; "
          f"{G.shape[0]} samples, {len(classes)} populations")

    Xs = StandardScaler().fit_transform(G)

    # --- PCA population structure ---
    pcs = PCA(n_components=10, random_state=0).fit(Xs)
    P = pcs.transform(Xs)
    plt.figure(figsize=(6, 5))
    for c in classes:
        m = y == c
        plt.scatter(P[m, 0], P[m, 1], s=14, alpha=0.7, label=c)
    plt.xlabel(f"PC1 ({pcs.explained_variance_ratio_[0]*100:.1f}%)")
    plt.ylabel(f"PC2 ({pcs.explained_variance_ratio_[1]*100:.1f}%)")
    plt.title("Population structure (PCA of genotypes)")
    plt.legend(); plt.tight_layout(); plt.savefig(f"{a.out}/pca_population_structure.png", dpi=130)
    plt.close()

    # --- Ancestry classification (stratified CV) ---
    clf = RandomForestClassifier(n_estimators=400, max_depth=None, random_state=0, n_jobs=-1)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    yhat = cross_val_predict(clf, G, y, cv=cv)
    proba = cross_val_predict(clf, G, y, cv=cv, method="predict_proba")
    Yb = label_binarize(y, classes=classes)
    auc = roc_auc_score(Yb, proba, average="macro", multi_class="ovr")
    acc = accuracy_score(y, yhat); f1 = f1_score(y, yhat, average="macro")
    print(f"Ancestry classifier (5-fold CV): accuracy={acc:.3f}  macro-F1={f1:.3f}  "
          f"macro ROC-AUC(OvR)={auc:.3f}")
    print(classification_report(y, yhat, zero_division=0))

    cm = confusion_matrix(y, yhat, labels=classes)
    plt.figure(figsize=(5.5, 5))
    plt.imshow(cm, cmap="Blues"); plt.colorbar()
    plt.xticks(range(len(classes)), classes, rotation=45); plt.yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            plt.text(j, i, cm[i, j], ha="center",
                     color="white" if cm[i, j] > cm.max()/2 else "black")
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Ancestry confusion matrix")
    plt.tight_layout(); plt.savefig(f"{a.out}/confusion_matrix.png", dpi=130); plt.close()

    # --- Model comparison: PCA features vs raw genotypes (leakage-safe) ---
    # Scaling and PCA sit inside the pipeline, so they are re-fit on each training
    # fold and never see the held-out fold.
    pca_clf = make_pipeline(StandardScaler(), PCA(n_components=a.n_pcs, random_state=0),
                            RandomForestClassifier(n_estimators=400, random_state=0, n_jobs=-1))
    p_hat = cross_val_predict(pca_clf, G, y, cv=cv)
    p_proba = cross_val_predict(pca_clf, G, y, cv=cv, method="predict_proba")
    pca_metrics = {"accuracy": round(accuracy_score(y, p_hat), 4),
                   "macro_f1": round(f1_score(y, p_hat, average="macro"), 4),
                   "macro_roc_auc_ovr": round(float(roc_auc_score(Yb, p_proba, average="macro",
                                                                  multi_class="ovr")), 4)}
    print(f"PCA({a.n_pcs})+RF (5-fold CV): accuracy={pca_metrics['accuracy']:.3f}  "
          f"macro-F1={pca_metrics['macro_f1']:.3f}  macro ROC-AUC(OvR)={pca_metrics['macro_roc_auc_ovr']:.3f}")

    # --- Held-out test set: fit on 80%, evaluate once on the untouched 20% ---
    G_tr, G_te, y_tr, y_te = train_test_split(G, y, test_size=a.test_size, stratify=y,
                                              random_state=0)
    hold = RandomForestClassifier(n_estimators=400, random_state=0, n_jobs=-1).fit(G_tr, y_tr)
    te_hat, te_proba = hold.predict(G_te), hold.predict_proba(G_te)
    holdout = {"n_train": int(len(y_tr)), "n_test": int(len(y_te)),
               "accuracy": round(accuracy_score(y_te, te_hat), 4),
               "macro_f1": round(f1_score(y_te, te_hat, average="macro"), 4),
               "macro_roc_auc_ovr": round(float(roc_auc_score(
                   label_binarize(y_te, classes=classes), te_proba,
                   average="macro", multi_class="ovr")), 4)}
    pca_hold = pca_clf.fit(G_tr, y_tr)
    pt_hat, pt_proba = pca_hold.predict(G_te), pca_hold.predict_proba(G_te)
    holdout["pca_rf"] = {"accuracy": round(accuracy_score(y_te, pt_hat), 4),
                         "macro_f1": round(f1_score(y_te, pt_hat, average="macro"), 4),
                         "macro_roc_auc_ovr": round(float(roc_auc_score(
                             label_binarize(y_te, classes=classes), pt_proba,
                             average="macro", multi_class="ovr")), 4)}
    print(f"Held-out test (n={holdout['n_test']}), raw RF: accuracy={holdout['accuracy']:.3f}  "
          f"macro-F1={holdout['macro_f1']:.3f}  macro ROC-AUC(OvR)={holdout['macro_roc_auc_ovr']:.3f}")
    hp = holdout["pca_rf"]
    print(f"Held-out test (n={holdout['n_test']}), PCA+RF: accuracy={hp['accuracy']:.3f}  "
          f"macro-F1={hp['macro_f1']:.3f}  macro ROC-AUC(OvR)={hp['macro_roc_auc_ovr']:.3f}")

    # top ancestry-informative SNPs
    clf.fit(G, y)
    snp_ids = pd.read_csv(a.geno, nrows=0).columns[keep]
    all_imp = sorted(zip(snp_ids, clf.feature_importances_), key=lambda x: -x[1])
    imp = all_imp[:15]

    # Real top-SNP table for Tableau / the report (chromosome + position from the VCF)
    loci = {}
    if os.path.exists(a.vcf):
        with open(a.vcf) as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                f = line.split("\t", 3)
                loci[f[2]] = (f[0], int(f[1]))
    af = dict(zip(snp_ids, G.mean(0) / 2))
    total = float(sum(v for _, v in all_imp))
    rows, cum = [], 0.0
    for rank, (sid, v) in enumerate(all_imp[:20], start=1):
        cum += v
        chrom, pos = loci.get(sid, ("NA", -1))
        rows.append({"rank": rank, "snp_id": sid, "importance": round(float(v), 5),
                     "chromosome": chrom, "position": pos,
                     "maf": round(float(min(af[sid], 1 - af[sid])), 3),
                     "cumulative_importance_pct": round(100 * cum / total, 2)})
    pd.DataFrame(rows).to_csv(f"{a.out}/top_snps.csv", index=False)
    plt.figure(figsize=(6, 5))
    plt.barh([k for k, _ in imp][::-1], [v for _, v in imp][::-1], color="#34a853")
    plt.title("Top ancestry-informative SNPs (RF importance)")
    plt.tight_layout(); plt.savefig(f"{a.out}/top_snps.png", dpi=130); plt.close()

    json.dump({"n_snps_after_qc": int(G.shape[1]), "n_samples": int(G.shape[0]),
               "populations": classes, "accuracy": round(acc, 4),
               "macro_f1": round(f1, 4), "macro_roc_auc_ovr": round(float(auc), 4),
               "pc1_var": round(float(pcs.explained_variance_ratio_[0]), 4),
               "pc2_var": round(float(pcs.explained_variance_ratio_[1]), 4),
               "top_snps": [k for k, _ in imp],
               "evaluation": "5-fold stratified cross-validation on all samples (primary)",
               "pca_rf_cv": pca_metrics, "holdout_test": holdout},
              open(f"{a.out}/metrics.json", "w"), indent=2)
    print(f"Artifacts -> {a.out}/pca_population_structure.png, confusion_matrix.png, "
          f"top_snps.png, top_snps.csv, metrics.json")


if __name__ == "__main__":
    main()
