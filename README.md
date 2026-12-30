# Advanced Machine Learning: WDBC reliability study

An auditable offline comparative study with **logistic regression**, a compact
**ANN/MLP**, and **K-means**, implemented with NumPy.

The held-out comparison covers 88 of the 569 UCI cases. At the validation-selected cutoff of 0.50, the neural network detected one more malignant case. Both models correctly classified all 55 benign cases.

| Model | Correct | Malignant recall | Macro F1 | Brier score |
|---|---:|---:|---:|---:|
| Majority class | 55/88 | 0/33 | 0.3846 | 0.3750 |
| Logistic regression | 86/88 | 31/33 | 0.9754 | 0.0190 |
| Neural network | 87/88 | 32/33 | 0.9878 | 0.0139 |

Both models ranked every malignant example above every benign one (ROC AUC 1.00). A fixed probability cutoff still missed cases. The paired 95% bootstrap interval for the ANN recall advantage spans 0 to 9.09 percentage points. This split gives insufficient evidence for a consistent advantage. The validation recall target left both cutoffs unchanged. K-means selected two groups, with test adjusted Rand index 0.742 and silhouette 0.324.

[Results](results/final/test_metrics.csv) · [Intervals](results/final/bootstrap_intervals.csv) · [Frozen choices](results/final/frozen_choices.json) · [Audit](verification/independent.json)

![Training clusters projected onto PCA axes](results/final/plots/03_clusters.png)

## Research question

Does a compact ANN improve malignant recall and macro F1 over L2-regularized
logistic regression, and how does a validation-selected recall-target threshold
affect specificity? K-means separately investigates label-free group geometry.
This is an educational benchmark, not a clinical diagnostic system.

## Environment

Python 3.12.16; NumPy 2.3.5; pandas 3.0.1; Pillow 13.0.0. Exact versions are in
requirements.txt. Use an existing environment with those packages. No installer,
network client or automatic data downloader is invoked by the experiment.
scikit-learn, SciPy and Matplotlib are not required.

## Run

From the repository root:

```text
python -m unittest discover -s tests -v
python -m src.experiment --data data/raw/wdbc.data --out results/primary
```

The dataset is included under CC BY 4.0. See [data provenance](data/raw/README.md). Use a fresh output folder for each run. The submitted outputs are in results/final. To independently recompute metrics from the stored weights and check the manifest, run:

```text
python tools/audit_results.py
python tools/audit_results.py --out results/primary --receipt results/primary_audit.json
```

The second audit requires the new run. Timing, platform metadata and binary serialization can vary. Compare predictions and metrics before comparing file hashes across machines. Keep the checked-in data and result bytes intact.

## Protocol

1. Validate the authoritative 569-by-32 raw schema, numerical values, labels and
   IDs. Reject unexpected inputs. Audit exact predictor duplicates; reject
   conflicting labels and remove same-label copies before partitioning.
2. Stratify by diagnosis with seed 42: floor(70%) training, floor(15%) validation,
   and remaining rows test within each class. Store exact indices. IDs never
   enter a predictor. Unknown patient grouping remains a limitation.
3. Fit standardization only on training rows. Keep outliers while reporting
   training IQR flags, statistics, histograms and correlations.
4. Compare regularized Newton logistic regression with a 16/32-unit ReLU ANN.
   Both minimize mean BCE plus L2 weight regularization. ANN uses full-batch
   Adam, learning rate 0.003 and a fixed 600-epoch budget.
5. Select each family by validation macro F1 at 0.5, tie by lower log loss.
   Choose a separate validation threshold maximizing specificity subject to
   malignant recall >=0.95. This target is illustrative, not clinical guidance.
6. Select K-means k=2..6 by training silhouette, with ten restarts per candidate.
   Diagnosis labels do not select k. PCA is a training-only display, not the
   clustering space. Report silhouette, Davies-Bouldin and external ARI.
7. Freeze choices before first test inference and do not refit. Report both
   fixed threshold policies, majority baseline, accuracy, malignant precision,
   recall, F1, macro/weighted F1, specificity, ROC-AUC, AP, Brier and log loss.
8. Deeper analyses: validation threshold curves and mean-only feature ablation;
   development-only split sensitivity; validation permutation inspection; paired
   stratified conditional test-bootstrap intervals. Test data do not tune choices.

## Saved outputs

The pipeline writes raw-data SHA-256, configuration and split indices, training
EDA tables/figures, validation search and thresholds, frozen choices, test scores
and predictions, cluster profiles/metrics, model arrays, permutation importance,
ablation, sensitivity and bootstrap tables, plus a file-hash run manifest.
The full study used 397 training, 84 validation and 88 test rows. See results/STATUS.json.

## Verification and limitations

The 13-check unittest suite tests both analytic gradients against finite
differences; hand metrics and ties; split/scaler behavior; simple model learning;
threshold and bootstrap logic; source schema/duplicate handling; and an
end-to-end **artificial fixture**. Temporary fixture results are explicitly
marked artificial and cleaned up. They must not be cited as real-data findings.
External validation, demographic fairness, clinical calibration
and clinical safety have not been verified. A random row holdout cannot establish
future-site or patient-level generalization. Conditional bootstrap intervals
exclude training, selection and prevalence uncertainty.

## Source layout

| File | Purpose |
|---|---|
| src/models.py | Standardizer, Newton LR, Adam ANN, k-means++/Lloyd |
| src/metrics.py | Classification, clustering, threshold and uncertainty estimators |
| src/experiment.py | Strict local loader and leakage-safe experiment |
| src/plots.py | Labelled offline figures using Pillow |
| tests/test_core.py | Numerical, integrity and artificial-pipeline checks |
| config.json | Predeclared seeds, search grids and operating policy |
| docs/SOURCES.md | Dataset and methodological source record |
| docs/AI_USE_DISCLOSURE.md | Transparent substantial AI-assistance statement |

## Academic integrity and privacy

This is an AI-assisted project. The assistant substantially authored code,
tests, protocol and documentation and ran the real experiment and recorded checks.
Students must follow their actual university policy, review and reproduce the
work, and record their own contributions honestly. Do not infer permission from
the existence of this repository. Student registration numbers and submission
documents are intentionally excluded from the public code tree.

Dataset: Wolberg et al. (1993), Breast Cancer Wisconsin (Diagnostic), UCI Machine
Learning Repository, DOI https://doi.org/10.24432/C5DW2B, CC BY 4.0 as identified
by UCI. Data are included with attribution and normalized line endings. See docs/SOURCES.md for inspected
documentation and precise boundaries of the source review.
