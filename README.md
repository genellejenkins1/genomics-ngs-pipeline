# Genomic Ancestry Pipeline — NGS Variant Calling → Population Structure → ML

[![Pipeline](https://github.com/genellejenkins1/genomics-ngs-pipeline/actions/workflows/pipeline.yml/badge.svg)](https://github.com/genellejenkins1/genomics-ngs-pipeline/actions/workflows/pipeline.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)

A reproducible bioinformatics project that goes from raw sequencing reads to a
machine-learning model: an **upstream NGS variant-calling workflow** (FASTQ → BWA-MEM →
GATK → VCF) and a **downstream analysis** that performs variant QC, visualizes
**population structure with PCA**, and trains an **ancestry classifier** with
cross-validated evaluation.

Built to demonstrate the NGS / computational-biology skills (BWA, STAR, GATK, variant
analysis, population genetics, ML on genomic data) end to end.

---

## Screenshots

**Ancestry confusion matrix** — random forest classifier on 450-sample simulated cohort (macro ROC-AUC 0.96):

![Confusion Matrix](docs/genomics_screenshot1.png)

**PCA population structure** — 4 populations separated in genotype space (Balding–Nichols, Fst≈0.015):

![PCA Population Structure](docs/genomics_screenshot2.png)

**Nucleotide diversity** — π vs Watterson's θ, Tajima's D, and segregating sites per population (Biopython):

![Nucleotide Diversity](docs/genomics_screenshot3.png)

**Tableau dashboard** — PCA scatter, pairwise distance heatmap, diversity bars, Tajima's D, and top SNP ranking:

![Tableau Dashboard](docs/genomics_tableau.png)

---

## Two layers

### 1. Upstream — NGS variant calling (`workflow/Snakefile`)
A Snakemake pipeline implementing the GATK germline short-variant best-practice flow:

```
FASTQ → fastp (QC/trim) → BWA-MEM align → samtools sort/index
      → GATK MarkDuplicates → HaplotypeCaller (GVCF)
      → CombineGVCFs → GenotypeGVCFs → cohort VCF
```

Tools are pinned in `workflow/envs/*.yaml` (bioconda). An RNA-seq variant caller swaps
BWA for a **STAR** 2-pass alignment. Run with `snakemake --cores 8 --use-conda`.
*(Requires reference + reads; this layer documents the real workflow.)*

### 2. Downstream — population structure + ML (runs offline)
`scripts/population_analysis.py` takes a genotype matrix and:
- **QC-filters** variants by minor-allele frequency,
- runs **PCA** to visualize population structure,
- trains a **random-forest ancestry classifier** with 5-fold stratified CV,
- reports **accuracy, macro-F1, one-vs-rest ROC-AUC**, a confusion matrix, and the
  **top ancestry-informative SNPs**.

`scripts/simulate_genotypes.py` generates a population-structured cohort (Balding–
Nichols model) and a real **VCF**, so the whole downstream runs with no external data.
Swap in a 1000 Genomes / GATK-produced VCF (load via scikit-allel or pysam) for real data.

---

## Quick start (downstream, offline)
```bash
pip install -r requirements.txt
python scripts/simulate_genotypes.py          # -> data/genotypes.csv, samples.csv, cohort.vcf
python scripts/biopython_diversity.py         # -> results/diversity/ (pi, Watterson's theta, FASTA)
python scripts/population_analysis.py --out results
python scripts/llm_variant_reporter.py        # -> LLM-generated results section (template or GPT/Claude)
python tableau/export_for_tableau.py          # -> tableau/*.csv (open genomics_dashboard.twb in Tableau Public)
jupyter notebook notebooks/population_genetics_eda.ipynb  # -> interactive analysis
```

## Results (simulated cohort: 450 samples, 500 SNPs, 4 populations, Fst≈0.015)
| Metric | Value |
|---|---|
| Ancestry accuracy (5-fold CV) | **0.79** |
| Macro-F1 | 0.79 |
| Macro ROC-AUC (one-vs-rest) | **0.96** |

Artifacts in [`results/`](results/): `pca_population_structure.png` (clear clustering),
`confusion_matrix.png` (errors concentrate between the closest populations, as expected),
`top_snps.png`, `metrics.json`.

> The Fst is deliberately low so the task is non-trivial and the metrics are realistic.
> On real continental-scale data, ancestry separation is typically much sharper.

## Architecture

Full data-flow diagram (Mermaid): [`docs/architecture.md`](docs/architecture.md)

Two layers — Snakemake NGS upstream → Python/ML/Biopython downstream → LLM reporting + Tableau.

---

## Skills demonstrated
NGS variant calling (BWA, GATK, samtools, fastp) · Snakemake reproducible workflows ·
STAR (RNA-seq variant) · variant QC · **Biopython** (Seq, SeqRecord, SeqIO, consensus
reconstruction) · population-genetics PCA · nucleotide diversity (π, Watterson's θ,
Tajima's D) · multiclass ML with proper CV/ROC-AUC · genomic feature importance ·
**LLM scientific reporting** (GPT-4o / Claude with deterministic fallback) ·
**Tableau** (PCA scatter, diversity bar charts, pairwise heatmap, SNP ranking) ·
conda environment management.

## Not for clinical use
Demonstration project on simulated data.
