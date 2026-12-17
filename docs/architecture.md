# Architecture — Genomic Ancestry Pipeline

## Full pipeline

```mermaid
flowchart TD
    subgraph Upstream["Upstream — NGS Variant Calling (workflow/Snakefile)"]
        FASTQ["FASTQ reads"] --> fastp["fastp QC/trim"]
        fastp --> BWA["BWA-MEM align"]
        BWA --> sort["samtools sort/index"]
        sort --> markdup["GATK MarkDuplicates"]
        markdup --> HC["HaplotypeCaller → GVCF"]
        HC --> combine["CombineGVCFs"]
        combine --> gg["GenotypeGVCFs"]
        gg --> geno["VariantFiltration → filtered cohort VCF"]
        geno --> summ["variant_summary.tsv\nread QC · recall vs truth"]
        testdata["make_test_data.py\nsynthetic reads + truth (CI)"] --> FASTQ
    end

    subgraph Simulation["Offline Simulation (no reads required)"]
        sim["simulate_genotypes.py\nBalding–Nichols model\n450 samples · 500 SNPs · 4 pops · Fst≈0.015"]
        sim --> geno_csv["data/genotypes.csv"]
        sim --> samples_csv["data/samples.csv"]
        sim --> vcf["data/cohort.vcf"]
    end

    geno --> downstream
    vcf --> downstream

    subgraph downstream["Downstream Analysis"]
        geno_csv --> qc["MAF QC filter\n≥5% threshold"]
        qc --> pca["PCA\npopulation structure"]
        qc --> clf["Random Forest\nancestry classifier\n5-fold stratified CV\n+ PCA-feature model\n+ 20% held-out test"]
        vcf --> biodiv["biopython_diversity.py\nπ · θW · Tajima's D\nconsensus FASTA"]
    end

    subgraph Results["Results & Reporting"]
        pca --> pca_png["results/pca_population_structure.png"]
        clf --> cm_png["results/confusion_matrix.png"]
        clf --> snps_png["results/top_snps.png"]
        clf --> metrics["results/metrics.json\nRF acc=0.79 · AUC=0.96\nPCA+RF acc=0.92 · AUC=0.99"]
        biodiv --> div_json["results/diversity/\nnucleotide_diversity.json\nconsensus_sequences.fasta"]
        metrics --> llm["llm_variant_reporter.py\nResults section narrative\n(GPT-4o-mini / Claude Haiku / template)"]
        div_json --> llm
        llm --> report["results/report.md"]
    end

    subgraph Tableau["Tableau Dashboard"]
        geno_csv --> tab_export["export_for_tableau.py"]
        metrics --> tab_export
        div_json --> tab_export
        tab_export --> twb["tableau/genomics_dashboard.twb\nPCA scatter · diversity bars\npairwise heatmap · SNP ranking"]
    end

    subgraph Notebook["EDA Notebook"]
        geno_csv --> nb["notebooks/population_genetics_eda.ipynb\nMAF histogram · AFS · Plotly PCA\nnucleotide diversity · ROC curves\npairwise Hamming heatmap"]
        samples_csv --> nb
        div_json --> nb
        metrics --> nb
    end
```

## Layers

| Layer | Entry point | Key outputs |
|---|---|---|
| NGS variant calling | `workflow/Snakefile` | cohort VCF |
| Simulation (offline) | `scripts/simulate_genotypes.py` | genotypes.csv · samples.csv · cohort.vcf |
| Population structure + ML | `scripts/population_analysis.py` | PCA PNG · confusion matrix · metrics.json |
| Nucleotide diversity | `scripts/biopython_diversity.py` | π · θW · Tajima's D · consensus FASTA |
| LLM reporting | `scripts/llm_variant_reporter.py` | results/report.md |
| Tableau export | `tableau/export_for_tableau.py` | 5 CSVs → genomics_dashboard.twb |
| EDA notebook | `notebooks/population_genetics_eda.ipynb` | interactive analysis with Plotly |

## Key design decisions

- **Low Fst (0.015)** — deliberately non-trivial ancestry separation; real continental-scale data achieves much higher separation
- **Leakage-aware CV** — classifier uses `cross_val_predict` with `StratifiedKFold`; no test-set contamination
- **Allele-count diversity stats + Biopython I/O** — π, θW and Tajima's D come from per-population allele counts over 2n chromosomes (phase-independent); Biopython Seq/SeqRecord/SeqIO builds and writes the per-population consensus FASTA
- **LLM fallback** — `llm_variant_reporter.py` works without an API key via a deterministic template; set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` for narrative generation
