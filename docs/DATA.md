# Data requirements

No data or pretrained weights are included. The synthetic example runs without external files.

For the provided real-data runners, supply a legally obtained, normalized H5AD with:

- a dense numeric matrix `X` with cells as rows and features as columns;
- `obs/cell_type_int` containing biological label identifiers for evaluation (and supervised training only where explicitly selected);
- a consistent, documented feature ordering and preprocessing pipeline.

Sparse matrix ingestion, raw count normalization and gene-ID matching are not implemented in this release. The supplied real-data commands do not download datasets or reconstruct the exact historical preprocessing.

## Starting points for independently obtaining appropriate public data

- [Benchmarking automatic cell type annotation methods for scRNA-seq data](https://github.com/tabdelaal/scRNAseq_Benchmark) and the associated [Zenodo data record](https://zenodo.org/record/3357167).
- [Baron pancreas dataset, GEO GSE84133](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE84133).
- [Tabula Muris, GEO GSE109774](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE109774).
- [CellBench / sc_mixology](https://github.com/LuyiTian/sc_mixology).

These are primary source pointers, not a claim that downloading these records produces the exact archived H5AD subsets or reproduces the article. Consult each source's license and usage terms. Do not distribute third-party data without the appropriate permission. For comparisons, retain source/accession, version, preprocessing settings, split seed, and evaluation protocol.
