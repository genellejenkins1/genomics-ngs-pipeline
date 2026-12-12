# Genomic Ancestry Pipeline — NGS Variant Calling → Population Structure → ML

[![Pipeline](https://github.com/genellejenkins1/genomics-ngs-pipeline/actions/workflows/pipeline.yml/badge.svg)](https://github.com/genellejenkins1/genomics-ngs-pipeline/actions/workflows/pipeline.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)

A reproducible bioinformatics project that goes from raw sequencing reads to a
machine-learning model: an **upstream NGS variant-calling workflow** (FASTQ → fastp →
BWA-MEM → GATK → filtered VCF) that runs end to end in CI on synthetic reads, and a
**downstream analysis** that performs variant QC, visualizes **population structure with
PCA**, computes **nucleotide diversity and Tajima's D**, and trains an **ancestry
classifier** evaluated with cross-validation and a held-out test set.

Built to demonstrate NGS and computational-biology skills (fastp, BWA, Samtools, GATK,
Snakemake, variant analysis, population genetics, ML on genomic data) end to end.

---

## Screenshots

**Ancestry confusion matrix** — random forest classifier on 450-sample simulated cohort (macro ROC-AUC 0.96):

![Confusion Matrix](docs/genomics_screenshot1.png)

**PCA population structure** — 4 populations separated in genotype space (Balding–Nichols, Fst≈0.015):

![PCA Population Structure](docs/genomics_screenshot2.png)

**Nucleotide diversity** — π vs Watterson's θ, Tajima's D, and segregating sites per population
*(screenshot shows the earlier one-sequence-per-sample D ≈ +2.2; current values are ≈ +4.2)*:

![Nucleotide Diversity](docs/genomics_screenshot3.png)

**Tableau dashboard** — PCA scatter, pairwise distance heatmap, diversity bars, Tajima's D, and top SNP ranking
*(screenshot predates the real top-SNP export and the 2n-chromosome Tajima's D; re-export pending)*:

![Tableau Dashboard](docs/genomics_tableau.png)

---

## Two layers

### 1. Upstream — NGS variant calling (`workflow/Snakefile`)
A Snakemake pipeline implementing the GATK germline short-variant best-practice flow:

```
reference → bwa index · samtools faidx · CreateSequenceDictionary
FASTQ → fastp (QC/trim) → BWA-MEM align → samtools sort/index
      → GATK MarkDuplicates → HaplotypeCaller (GVCF)
      → CombineGVCFs → GenotypeGVCFs → VariantFiltration (GATK hard filters)
      → cohort.filtered.vcf.gz + variant_summary.tsv (read QC, calls, recall vs truth)
```

Samples are read from `config/samples.tsv`; paths live in `config/config.yaml`.
Tools are pinned in `workflow/envs/*.yaml` (bioconda).

**Tested end to end.** `workflow/scripts/make_test_data.py` builds a synthetic 20 kb
reference and ~30x paired-end reads for 3 samples with 40 planted SNP sites. On every
push, GitHub Actions runs the full workflow on that data and fails if recall or precision
against the planted truth set drops below 0.95. Current run: 90/90 planted variant calls
recovered, 100% precision, 100% genotype concordance. (This is a correctness test on
clean simulated reads, not a benchmark on real data.)

```bash
python workflow/scripts/make_test_data.py   # -> test/, config/samples.tsv
snakemake --cores 4                         # tools on PATH, or add --use-conda
cat ngs_results/variant_summary.tsv
```

For real data, point `config/config.yaml` at your own sample sheet and reference and leave
`truth` empty.

### 2. Downstream — population structure + ML (runs offline)
`scripts/population_analysis.py` takes a genotype matrix and:
- **QC-filters** variants by minor-allele frequency,
- runs **PCA** to visualize population structure,
- trains a **random-forest ancestry classifier** with 5-fold stratified CV,
- compares it with a **PCA-feature model** (scaling + PCA + random forest inside one
  pipeline, so PCA is re-fit on each training fold and never sees held-out samples),
- evaluates both on a **stratified 20% held-out test set**,
- reports **accuracy, macro-F1, one-vs-rest ROC-AUC**, a confusion matrix, and the
  **top ancestry-informative SNPs**.

`scripts/biopython_diversity.py` computes per-population **nucleotide diversity (π)**,
**Watterson's θ**, and **Tajima's D** (Tajima 1989, full variance constants) from allele
counts over all 2n chromosomes (phase-independent), and writes a per-population consensus
FASTA with Biopython `Seq` / `SeqRecord` / `SeqIO`. π and θW are reported per analysed
variant site. The D implementation matches an independent site-frequency-spectrum
calculation and gives D ≈ 0 on a neutral (1/i) spectrum.

`scripts/simulate_genotypes.py` generates a population-structured cohort (Balding–
Nichols model) and a real **VCF**, so the whole downstream runs with no external data.
Swap in a 1000 Genomes / GATK-produced VCF (load via scikit-allel or pysam) for real data.

---

## Quick start (downstream, offline)
```bash
pip install -r requirements.txt
python scripts/simulate_genotypes.py          # -> data/genotypes.csv, samples.csv, cohort.vcf
python scripts/biopython_diversity.py         # -> results/diversity/ (pi, Watterson's theta, Tajima's D, FASTA)
python scripts/population_analysis.py --out results
python scripts/llm_variant_reporter.py        # -> LLM-generated results section (template or GPT/Claude)
python tableau/export_for_tableau.py          # -> tableau/*.csv (open genomics_dashboard.twb in Tableau Public)
jupyter notebook notebooks/population_genetics_eda.ipynb  # -> interactive analysis
```

## Results (simulated cohort: 450 samples, 500 SNPs, 4 populations, Fst≈0.015)
| Model | Evaluation | Accuracy | Macro-F1 | Macro ROC-AUC (OvR) |
|---|---|---|---|---|
| Random forest on genotypes | 5-fold stratified CV | 0.79 | 0.79 | 0.96 |
| Random forest on genotypes | Held-out test (n=90) | 0.80 | 0.79 | 0.96 |
| PCA (20 PCs) + random forest | 5-fold stratified CV | **0.92** | **0.91** | **0.99** |
| PCA (20 PCs) + random forest | Held-out test (n=90) | 0.88 | 0.88 | 0.99 |

PCA helps because ancestry signal is spread thinly across hundreds of SNPs; the leading
components pool it into a few strong features.

**Tajima's D ≈ +4.1 to +4.3 in every population.** This is expected from the simulation,
not a biological signal: SNPs are drawn at intermediate ancestral frequencies (0.1 to 0.9)
and only polymorphic sites are kept, so rare variants are absent and π far exceeds θW (the
same ascertainment bias seen with genotyping arrays). Real inference about selection or
demography needs full sequence data and a coalescent null model.

Artifacts in [`results/`](results/): `pca_population_structure.png` (populations overlap
heavily at this Fst; PC1 explains ~1.3% of variance), `confusion_matrix.png`,
`top_snps.png`, `top_snps.csv` (real RF importances with chromosome, position and MAF),
`metrics.json`. The Tableau export and report generator read these files directly and
stop with a clear error if an upstream step hasn't run; they never substitute placeholder data.

> The Fst is deliberately low so the task is non-trivial and the metrics are realistic.
> On real continental-scale data, ancestry separation is typically much sharper.

## Architecture

Full data-flow diagram (Mermaid): [`docs/architecture.md`](docs/architecture.md)

Two layers — Snakemake NGS upstream (CI-tested on synthetic reads) → Python/ML/Biopython downstream → LLM reporting + Tableau.

---

## Skills demonstrated
NGS variant calling (BWA, GATK, samtools, fastp) · Snakemake reproducible workflows
tested in CI against a truth set · GATK hard filtering · variant QC · **Biopython** (Seq, SeqRecord, SeqIO, consensus
reconstruction) · population-genetics PCA · nucleotide diversity (π, Watterson's θ,
Tajima's D) · multiclass ML with leakage-safe CV, held-out testing, and PCA-feature model comparison ·
genomic feature importance ·
**LLM scientific reporting** (GPT-4o / Claude with deterministic fallback) ·
**Tableau** (PCA scatter, diversity bar charts, pairwise heatmap, SNP ranking) ·
conda environment management.

## Not for clinical use
Demonstration project on simulated data.
