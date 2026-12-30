"""Verify the released WDBC experiment independently of src, without fitting.

Run python tools/audit_results.py from the project root. This checks numerical
consistency. It cannot establish external validity or clinical safety.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def compare(row, values):
    for key, value in values.items():
        np.testing.assert_allclose(float(row[key]), value, atol=1e-10, rtol=1e-9, err_msg=key)


def scores(y, p, t):
    """Count outcomes by integer encoding. AUC uses direct pairwise concordance."""
    tn, fp, fn, tp = np.bincount(2*y + (p >= t), minlength=4).astype(float)
    f1, f0 = 2*tp/(2*tp+fp+fn), 2*tn/(2*tn+fp+fn)
    diff = p[y == 1, None] - p[y == 0]
    auc = ((diff > 0).sum() + 0.5*(diff == 0).sum()) / diff.size
    # Average precision at each positive hit, including any ties at its score.
    ap = np.mean([y[p >= level].mean() for level in p[y == 1]])
    safe = np.clip(p, 1e-15, 1-1e-15)
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, n=len(y), threshold=t,
                recall=tp/(tp+fn), precision=tp/(tp+fp) if tp+fp else 0,
                specificity=tn/(tn+fp), accuracy=(tn+tp)/len(y),
                f1=f1, macro_f1=(f0+f1)/2, weighted_f1=((tn+fp)*f0+(tp+fn)*f1)/len(y),
                average_precision=ap, roc_auc=auc, brier=np.mean((p-y)**2),
                log_loss=-np.log(np.where(y, safe, 1-safe)).mean())


def bootstrap(y, predictions, repetitions):
    """One shared index vector per draw preserves the pairing of predictions."""
    rng = np.random.default_rng(4242)
    draws = {}
    groups = [np.where(y == c)[0] for c in (0, 1)]
    for _ in range(repetitions):
        ix = np.concatenate([rng.choice(g, len(g)) for g in groups])
        for name, (p, t) in predictions.items():
            s = scores(y[ix], p[ix], t)
            for key in ("macro_f1", "recall", "roc_auc"):
                draws.setdefault((name, key), []).append(s[key])
    for key in ("macro_f1", "recall", "roc_auc"):
        draws["ANN minus LR (paired)", key] = np.subtract(draws["ANN", key], draws["LR", key])
    return {k: np.percentile(v, [2.5, 97.5]) for k, v in draws.items()}


def audit(data, out):
    manifest = read(out / "run_manifest.json")
    require(manifest["status"] == "REAL DATA EXPERIMENT COMPLETED", "Requires a real run")
    for relative, expected in manifest["files"].items():
        file = out / relative.replace("\\", "/")
        require(digest(file) == expected, f"Manifest mismatch for {file}")
    require(digest(data) == read(out / "data_audit.json")["sha256"], "Raw file changed")
    cfg = read(out / "config.json")
    with data.open(encoding="utf-8-sig", newline="") as f:
        source = [r for r in csv.reader(f) if r]
    require(len(source) == 569 and all(len(r) == 32 for r in source), "Source dimensions")
    require(len({r[0] for r in source}) == len(source), "Duplicated IDs")
    require({r[1] for r in source} == {"M", "B"}, "Invalid labels")
    x = np.array([r[2:] for r in source], float)
    y = np.array([int(r[1] == "M") for r in source])
    require(y.sum() == 212 and np.isfinite(x).all() and len(np.unique(x, axis=0)) == 569,
            "Counts, nonfinite features or duplicate rows")
    splits = read(out / "split_indices.json")
    tr, va, te = (np.array(splits[k], int) for k in ("train", "validation", "test"))
    np.testing.assert_array_equal(np.sort(np.concatenate([tr, va, te])), np.arange(len(y)))
    # Replay the seeded allocation, including the final within-partition order.
    gen = np.random.default_rng(cfg["split_seed"])
    groups = [gen.permutation(np.where(y == c)[0]) for c in [0, 1]]
    groups = [np.split(g, np.cumsum([int(len(g) * cfg[f]) for f in
                                    ("train_fraction", "validation_fraction")])) for g in groups]
    partition = {}
    for key, idx, parts in zip(("train", "validation", "test"), (tr, va, te), zip(*groups)):
        np.testing.assert_array_equal(idx, gen.permutation(np.concatenate(parts)))
        partition[key] = {"n": len(idx), "malignant": int(y[idx].sum()), "benign": int((1-y[idx]).sum())}
    for row in table(out / "split_counts.csv"):
        compare(row, partition[row["split"]])
    mu, sd = x[tr].mean(axis=0), x[tr].std(axis=0)
    z = (x - mu) / sd
    frozen = read(out / "frozen_choices.json")
    pred = table(out / "test_predictions.csv")
    require([r["source_id"] for r in pred] == [source[i][0] for i in te], "Test identity mismatch")
    np.testing.assert_array_equal([int(r["true_malignant"]) for r in pred], y[te])
    fitted = {}
    for name in ("LR", "ANN", "KMeans"):
        with np.load(out / f"{name}_state.npz", allow_pickle=False) as state:
            np.testing.assert_allclose(state["mean"], mu, atol=1e-12)
            np.testing.assert_allclose(state["scale"], sd, atol=1e-12)
            if name == "LR":
                logits = z @ state["w"][:-1] + state["w"][-1]
            elif name == "ANN":
                hidden = np.clip(z @ state["w1"] + state["b1"], 0, None)
                logits = hidden @ state["w2"] + state["b2"].item()
            else:
                centers = state["centers"]
                continue
        p = np.exp(-np.logaddexp(0, -logits))
        saved = np.array([float(r[name + "_p_malignant"]) for r in pred])
        np.testing.assert_allclose(saved, p[te], atol=1e-12)
        choices = [r for r in table(out / "validation_search.csv") if r["model"] == name]
        winner = min(choices, key=lambda r: (-float(r["macro_f1"]), float(r["log_loss"])))
        choice = frozen["supervised"][name]
        require(json.loads(winner["params"]) == choice["params"], "Validation selection")
        compare(winner, scores(y[va], p[va], .5))
        # Independently evaluate the decision rule on all validation scores.
        grid = set(p[va]) | {0., .5, 1.}
        feasible = [t for t in grid if (p[va][y[va] == 1] >= t).mean() >= cfg["threshold_recall_target"]]
        best = min(feasible, key=lambda t: ((p[va][y[va] == 0] >= t).sum(), abs(t - .5), t))
        t = choice["threshold"]
        np.testing.assert_allclose(t, best, atol=1e-12)
        for policy, cutoff in (("default", .5), ("recall_target", t)):
            labels = [int(r[f"{name}_{policy}_pred"]) for r in pred]
            np.testing.assert_array_equal(labels, saved >= cutoff)
        fitted[name] = (saved, t)
    metric_rows = table(out / "test_metrics.csv")
    require(len(metric_rows) == 5, "Missing test metric rows")
    for row in metric_rows:
        p, t = fitted.get(row["model"], (np.full(len(te), float(y[tr].mean() >= .5)), .5))
        compare(row, scores(y[te], p, t if row["policy"] == "recall_target" else .5))
    selection = table(out / "cluster_selection.csv")
    chosen = min(selection, key=lambda r: (-float(r["silhouette"]), int(r["k"])))
    require(len(centers) == frozen["selected_k"] == int(chosen["k"]), "Cluster selection")
    assigned = np.linalg.norm(z[:, None, :] - centers, axis=-1).argmin(axis=1)
    for j, center in enumerate(centers):
        np.testing.assert_allclose(center, z[tr][assigned[tr] == j].mean(axis=0), atol=1e-12)
    for row in table(out / "test_cluster_crosstab.csv"):
        compare(row, {str(c): np.sum((assigned[te] == int(row["cluster"])) & (y[te] == c))
                      for c in (0, 1)})
    # Pair-count definition of adjusted Rand, independent of the tabular formula.
    i, j = np.triu_indices(len(te), 1)
    same_y = y[te][i] == y[te][j]
    same_cluster = assigned[te][i] == assigned[te][j]
    expected = same_y.mean() * same_cluster.mean()
    ari = ((same_y & same_cluster).mean() - expected) / ((same_y.mean() + same_cluster.mean()) / 2 - expected)
    compare(read(out / "test_cluster_metrics.json"), {"adjusted_rand": ari})
    intervals = bootstrap(y[te], fitted, cfg["bootstrap_replicates"])
    for row in table(out / "bootstrap_intervals.csv"):
        lo, hi = intervals.pop((row["comparison"], row["metric"]))
        compare(row, dict(low=lo, high=hi))
    require(not intervals, "Incomplete bootstrap intervals")
    return {"status": "PASS", "source_sha256": digest(data), "manifest_sha256": digest(out / "run_manifest.json"),
            "files_matching_manifest": len(manifest["files"]), "verified_partitions": partition,
            "checks": ["Seeded partition order, disjoint coverage, labels and IDs",
                       "Training-only means and scales in all three model states",
                       "Validation winner and independently recomputed decision thresholds",
                       "Test probabilities reconstructed from LR and ANN weights",
                       "Both decision policies and majority baseline, all test classification metrics",
                       "Training centroids, silhouette winner, test cross-tabulation and adjusted Rand",
                       "All nine stratified bootstrap intervals from paired draws"],
            "bootstrap_replicates": cfg["bootstrap_replicates"],
            "scope": "Saved result consistency. No retraining, source authentication or external validation."}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/raw/wdbc.data"))
    ap.add_argument("--out", type=Path, default=Path("results/final"))
    ap.add_argument("--receipt", type=Path, default=Path("verification/independent.json"))
    args = ap.parse_args()
    receipt = audit(args.data, args.out)
    args.receipt.parent.mkdir(exist_ok=True, parents=True)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))

