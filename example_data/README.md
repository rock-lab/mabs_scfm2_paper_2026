# Example dataset

A small dataset for checking that the pipeline runs and for showing the input
formats: two conditions (`7H9` and `SCFM2`), 20 genes plus 100 non-targeting
controls. `bash run_example.sh` runs the whole analysis on it.

```
example_data/
├── raw/
│   ├── library.tsv                    ID, orfs, size, Strength (one row per sgRNA)
│   ├── metadata_7H9.csv               one row per replicate column of the count files
│   ├── metadata_SCFM2.csv
│   ├── flatline_calls_7H9.tsv         optional: ID, inflection
│   ├── flatline_calls_SCFM2.tsv
│   ├── 7H9/counts_<sample>.tsv        raw counts: ID + one column per replicate
│   └── SCFM2/counts_<sample>.tsv
├── rnaseq/
│   └── DE_SCFM2_vs_7H9.tsv            DESeq2 table: gene, log2FoldChange, padj, ...
├── annotation/
│   └── mabs_module_categories_v12.txt orf <TAB> category_id <TAB> category_name
└── genes.txt                          the 20 example genes
```

The formats are described in the main [README](../README.md) and in each
script's `--help`.
