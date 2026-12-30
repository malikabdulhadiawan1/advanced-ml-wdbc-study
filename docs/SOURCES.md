# Sources and provenance

The attached **Semester Project.pdf** is authoritative for the academic brief.
**Sample-Solution of Assignment.pdf** was used only to understand report
organization (introduction, EDA, clustering, supervised models, evaluation,
conclusion, references, appendices). Its dataset, text, figures and results were
not copied. Its repeated test evaluation was not adopted.

1. UCI Machine Learning Repository. *Breast Cancer Wisconsin (Diagnostic)*.
   https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
   DOI https://doi.org/10.24432/C5DW2B. Metadata inspected 30 December 2026.
   Supports the expected schema, FNA-image-derived features, donation date and
   CC BY 4.0 attribution. The complete numeric data file was read from the UCI text endpoint and saved with LF row separators. See data/raw/README.md.
   UCI's supplied citation: Wolberg, W., Mangasarian, O., Street, N., & Street, W.
   (1993). *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository.
2. scikit-learn 1.7.2 documentation. *load_breast_cancer*.
   https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_breast_cancer.html
   Supports expected 569 records, 30 predictors, 212 malignant/357 benign, and
   mapping to the UCI diagnostic dataset. This loader was not executed.
3. scikit-learn 1.7.2 documentation. *MLPClassifier*.
   https://scikit-learn.org/1.7/modules/generated/sklearn.neural_network.MLPClassifier.html
   Consulted for conceptual model and optimization background; final code is an
   independent NumPy implementation with its exact objective/stopping rule
   stated in code. No scikit-learn equivalence is claimed.
4. scikit-learn 1.7.2 documentation. *Clustering*.
   https://scikit-learn.org/1.7/modules/clustering.html
   Consulted for K-means geometry, silhouette, Davies-Bouldin, ARI and limitations.
   No cluster-label-as-classifier claim is made.
5. Python packages used: NumPy 2.3.5 (https://numpy.org/), pandas 3.0.1
   (https://pandas.pydata.org/), Pillow 13.0.0 (https://python-pillow.github.io/).
   Document tooling is versioned separately. Package homepages here identify
   software; no new retrieval was made after the user's restriction.

UCI lists Street, Wolberg and Mangasarian (1993), *Nuclear feature extraction
for breast tumor diagnosis*, as the introductory paper. Only this bibliographic
listing was inspected, not the full paper; no paper-specific performance claim
or purported replication is included. This is a focused benchmark project,
not a systematic literature review or a claim of methodological novelty.
