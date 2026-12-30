# Wisconsin Diagnostic Breast Cancer data

The included **wdbc.data** contains all 569 rows in original order, read from https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data on 30 December 2026. The text extraction preserved field values and normalized line endings to LF.

Local SHA-256: d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a

License https://creativecommons.org/licenses/by/4.0/

Authoritative source: UCI Machine Learning Repository, Breast Cancer Wisconsin
(Diagnostic), dataset 17, https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
DOI: https://doi.org/10.24432/C5DW2B

Expected raw file: 569 lines, no header, 32 comma-separated columns: ID, diagnosis
(M/B), then 30 real numerical features. Expected labels are 212 malignant and
357 benign. The program checks these source invariants, rejects duplicate IDs,
checks all values and hashes the supplied bytes before training. Observed counts match the source documentation.

Dataset attribution as supplied by UCI: Wolberg, W., Mangasarian, O., Street, N.,
& Street, W. (1993). Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine
Learning Repository. CC BY 4.0 (UCI). Retain attribution if redistributing data.
Donation date shown by UCI: 31 October 1995. This is not the collection period;
an exact collection interval was not established from inspected documentation.

Do not use the Wisconsin Original or Prognostic datasets. They have different
schemas and tasks. Do not manually reconstruct rows from examples or use the
assignment sample as data. 
