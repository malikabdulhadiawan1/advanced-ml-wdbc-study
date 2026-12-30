"""Explicit binary classification, clustering, and uncertainty estimators."""
import numpy as np


def div(a, b):
    return float(a / b) if b else 0.0


def ranking_curves(y, p):
    """Tie-aware cumulative counts at distinct thresholds, descending score."""
    order = np.argsort(-p, kind='stable')
    y, p = np.asarray(y)[order], np.asarray(p)[order]
    ends = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]
    tp = np.cumsum(y)[ends]
    fp = (ends + 1) - tp
    tpr = np.r_[0, tp / max(1, y.sum())]
    fpr = np.r_[0, fp / max(1, (1 - y).sum())]
    recall = tp / max(1, y.sum())
    precision = tp / (tp + fp)
    return fpr, tpr, np.r_[0, recall], np.r_[1, precision]


def classification(y, p, threshold=.5):
    """Return malignant-positive metrics; undefined positive precision is zero.

    Macro F1 weights both classes equally. AP uses recall increments with no
    trapezoidal interpolation; it therefore differs from trapezoidal PR-AUC.
    """
    y, p = np.asarray(y, int), np.asarray(p, float)
    pred = p >= threshold
    tn = int(np.sum((y == 0) & ~pred)); fp = int(np.sum((y == 0) & pred))
    fn = int(np.sum((y == 1) & ~pred)); tp = int(np.sum((y == 1) & pred))
    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    f1 = div(2 * tp, 2 * tp + fp + fn)
    f0 = div(2 * tn, 2 * tn + fp + fn)
    fpr, tpr, rec, prec = ranking_curves(y, p)
    auc = float(np.trapezoid(tpr, fpr)) if len(np.unique(y)) == 2 else float('nan')
    ap = float(np.sum(np.diff(rec) * prec[1:])) if y.sum() else float('nan')
    q = np.clip(p, 1e-15, 1 - 1e-15)
    return dict(accuracy=div(tp + tn, len(y)), precision=precision, recall=recall,
                specificity=div(tn, tn + fp), f1=f1, macro_f1=(f0 + f1) / 2,
                weighted_f1=div((tn + fp) * f0 + (tp + fn) * f1, len(y)),
                roc_auc=auc, average_precision=ap,
                log_loss=float(-np.mean(y*np.log(q)+(1-y)*np.log1p(-q))),
                brier=float(np.mean((p-y)**2)), tn=tn, fp=fp, fn=fn, tp=tp,
                n=len(y), threshold=float(threshold))


def choose_threshold(y, p, recall_target=.95):
    """Choose using development labels only; freeze before any test inference."""
    candidates = sorted(set([0., .5, 1.] + np.asarray(p).tolist()))
    rows = [classification(y, p, t) for t in candidates]
    feasible = [r for r in rows if r['recall'] >= recall_target]
    winner = min(feasible, key=lambda r: (-r['specificity'], abs(r['threshold']-.5), r['threshold']))
    return winner['threshold'], rows


def cluster_metrics(x, labels):
    """Euclidean silhouette and Davies-Bouldin; invalid partitions fail explicitly."""
    labels = np.asarray(labels)
    unique = np.unique(labels)
    if not 1 < len(unique) < len(x):
        raise ValueError('Internal cluster metrics require 2..n-1 occupied clusters')
    distance = np.sqrt(np.maximum(((x[:, None] - x[None, :])**2).sum(axis=2), 0))
    silhouettes = []
    centers, scatter = [], []
    for k in unique:
        members = x[labels == k]
        center = members.mean(axis=0)
        centers.append(center)
        scatter.append(np.linalg.norm(members-center, axis=1).mean())
    for i in range(len(x)):
        own = labels == labels[i]
        if own.sum() == 1:
            silhouettes.append(0.)
            continue
        a = distance[i, own].sum() / (own.sum()-1)
        b = min(distance[i, labels == k].mean() for k in unique if k != labels[i])
        silhouettes.append(div(b-a, max(a,b)))
    centers = np.array(centers); scatter = np.array(scatter)
    separation = np.linalg.norm(centers[:, None]-centers[None, :], axis=2)
    np.fill_diagonal(separation, np.inf)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratios = (scatter[:, None]+scatter[None, :])/separation
    return dict(silhouette=float(np.mean(silhouettes)), davies_bouldin=float(ratios.max(axis=1).mean()))


def adjusted_rand(y, labels):
    _, a = np.unique(y, return_inverse=True); _, b = np.unique(labels, return_inverse=True)
    table = np.zeros((a.max()+1, b.max()+1), dtype=int)
    np.add.at(table, (a,b), 1)
    pairs = lambda v: np.sum(v*(v-1)/2)
    expected = pairs(table.sum(axis=1))*pairs(table.sum(axis=0))/max(1, pairs(np.array([len(y)])))
    upper = (pairs(table.sum(axis=1))+pairs(table.sum(axis=0)))/2
    return div(pairs(table)-expected, upper-expected) if upper != expected else 1.


def bootstrap_comparison(y, probabilities, thresholds, repetitions=2000, seed=4242):
    """Paired class-stratified bootstrap, fixed trained models and thresholds.

    Conditional intervals, not training/selection uncertainty or clinical guarantees.
    """
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == c) for c in [0,1]]
    if any(len(g)==0 for g in groups):
        raise ValueError('Both classes required for stratified bootstrap')
    values = {name:{m:[] for m in ['macro_f1','recall','roc_auc']} for name in probabilities}
    for _ in range(repetitions):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        for name, p in probabilities.items():
            scores = classification(y[idx], p[idx], thresholds[name])
            for metric in values[name]:
                values[name][metric].append(scores[metric])
    rows = []
    for name, scores in values.items():
        for metric, v in scores.items():
            lo, hi = np.quantile(v, [.025,.975])
            rows.append(dict(comparison=name, metric=metric, low=float(lo), high=float(hi)))
    if 'ANN' in values and 'LR' in values:
        for metric in values['ANN']:
            delta = np.array(values['ANN'][metric])-np.array(values['LR'][metric])
            lo, hi = np.quantile(delta, [.025,.975])
            rows.append(dict(comparison='ANN minus LR (paired)', metric=metric, low=float(lo), high=float(hi)))
    return rows
