"""Reproducible real-data experiment. Reads local wdbc.data; NEVER downloads.

python -m src.experiment --data data/raw/wdbc.data --out results/primary
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from .models import Standardizer, LogisticRegression, MLP, KMeans
from .metrics import classification, choose_threshold, cluster_metrics, adjusted_rand, bootstrap_comparison, ranking_curves
from .plots import line_plot, heatmap, bars, scatter_plot, histograms

BASE_FEATURES = ['radius','texture','perimeter','area','smoothness','compactness',
                 'concavity','concave points','symmetry','fractal dimension']
FEATURES = [f'{s} {f}' for s in ['mean','se','worst'] for f in BASE_FEATURES]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def load_data(path):
    """Strict source schema check; reject invalid source rather than guess."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'No local dataset at {path}. Supply UCI WDBC wdbc.data (32 comma-separated columns, no header). No automatic download is implemented.')
    raw = pd.read_csv(path, header=None, dtype={0:str,1:str})
    if raw.shape != (569,32):
        raise ValueError(f'Expected authoritative WDBC shape (569,32), got {raw.shape}')
    if set(raw[1]) != {'M','B'} or raw[1].value_counts().to_dict() != {'B':357,'M':212}:
        raise ValueError('Diagnosis labels/counts do not match documented WDBC dataset')
    if raw[0].duplicated().any():
        raise ValueError('Repeated source IDs: inspect before using a row-level split')
    x = raw.iloc[:,2:].apply(pd.to_numeric, errors='raise')
    x.columns = FEATURES
    if x.isna().any().any() or not np.isfinite(x.to_numpy()).all():
        raise ValueError('Unexpected missing/non-finite values; revise protocol explicitly')
    if (x < 0).any().any():
        raise ValueError('Unexpected negative morphological feature')
    y = (raw[1] == 'M').astype(int).to_numpy()
    # Deterministic exact predictor duplicate audit before split, preventing copy leakage.
    duplicate = x.duplicated(keep=False)
    if duplicate.any():
        for _, idx in x[duplicate].groupby(FEATURES, dropna=False).groups.items():
            if len(np.unique(y[list(idx)])) > 1:
                raise ValueError('Identical predictors with conflicting labels: manual review required')
    keep = ~x.duplicated(keep='first')
    audit = dict(source_rows=len(raw), source_features=30, missing_cells=int(x.isna().sum().sum()),
                 exact_predictor_duplicates_removed=int((~keep).sum()), source_counts={'benign':357,'malignant':212},
                 sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return x.loc[keep].reset_index(drop=True), y[keep], raw.loc[keep,0].to_numpy(), audit


def split_indices(y, seed=42, train_fraction=.7, validation_fraction=.15):
    """Within-class seeded shuffle; floor train/validation, remainder test."""
    rng = np.random.default_rng(seed)
    parts = [[],[],[]]
    for c in [0,1]:
        idx = rng.permutation(np.flatnonzero(y == c))
        a, b = int(len(idx)*train_fraction), int(len(idx)*validation_fraction)
        for target, rows in zip(parts, [idx[:a],idx[a:a+b],idx[a+b:]]):
            target.extend(rows.tolist())
    return tuple(rng.permutation(p).astype(int) for p in parts)


def candidates(config, seed):
    for l2 in config['lr_l2']:
        yield 'LR', {'l2':l2}, LogisticRegression(l2=l2)
    for hidden in config['mlp_hidden']:
        for l2 in config['mlp_l2']:
            params = dict(hidden=hidden,l2=l2,epochs=config['mlp_epochs'],
                          learning_rate=config['mlp_learning_rate'],seed=seed)
            yield 'ANN', params, MLP(**params)


def tune(xtrain, ytrain, xval, yval, config, seed):
    rows, winners = [], {}
    for name, params, model in candidates(config, seed):
        start = time.perf_counter(); model.fit(xtrain,ytrain); elapsed=time.perf_counter()-start
        scores = classification(yval, model.predict_proba(xval))
        row = dict(model=name,params=json.dumps(params,sort_keys=True),fit_seconds=elapsed,
                   iterations=model.n_iter_,converged=getattr(model,'converged_',None),**scores)
        rows.append(row)
        rank = (-scores['macro_f1'], scores['log_loss'])
        if name not in winners or rank < winners[name]['rank']:
            winners[name] = dict(model=model,params=params,rank=rank,fit_seconds=elapsed)
    return winners, rows


def run(data_path, out, config_path, fixture=False):
    """fixture=True is internal test-only, saves prominent artificial-data markers."""
    config = json.loads(Path(config_path).read_text())
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Output directory is not empty; use a new directory to preserve results')
    if fixture:
        rng=np.random.default_rng(912)
        x=pd.DataFrame(rng.normal(size=(180,30)),columns=FEATURES)
        y=(x.iloc[:,0]+.6*x.iloc[:,1]+rng.normal(0,.5,180)>0).astype(int).to_numpy()
        ids=np.array([f'ARTIFICIAL-{i}' for i in range(len(x))])
        audit={'status':'ARTIFICIAL IMPLEMENTATION FIXTURE, NOT WDBC, NOT RESEARCH EVIDENCE', 'source_rows':180, 'source_features':30}
    else:
        # Check missing file before creating results or output tables.
        x,y,ids,audit=load_data(data_path)
    out.mkdir(parents=True,exist_ok=True)
    (out/'plots').mkdir()
    write_json(out/'config.json', config)
    write_json(out/'data_audit.json', audit)
    tr,va,te=split_indices(y,config['split_seed'],config['train_fraction'],config['validation_fraction'])
    allparts=[set(tr),set(va),set(te)]
    assert not (allparts[0]&allparts[1] or allparts[0]&allparts[2] or allparts[1]&allparts[2])
    assert set.union(*allparts)==set(range(len(y)))
    write_json(out/'split_indices.json',dict(train=tr.tolist(),validation=va.tolist(),test=te.tolist()))
    pd.DataFrame([dict(split=n,n=len(i),benign=int((y[i]==0).sum()),malignant=int(y[i].sum()))
                  for n,i in [('train',tr),('validation',va),('test',te)]]).to_csv(out/'split_counts.csv',index=False)
    # Feature EDA uses training only. Test labels are used above only for stratification/counts.
    x.iloc[tr].describe().T.to_csv(out/'training_descriptive_statistics.csv')
    histograms(out/'plots/08_training_distributions.png',x.iloc[tr].to_numpy(),FEATURES,
               'Figure 8. Training feature distributions (10 fixed-width bins each)')
    q1=x.iloc[tr].quantile(.25);q3=x.iloc[tr].quantile(.75);iqr=q3-q1
    pd.DataFrame({'feature':FEATURES,'training_IQR_flag_count':((x.iloc[tr]<q1-1.5*iqr)|(x.iloc[tr]>q3+1.5*iqr)).sum().to_numpy()}).to_csv(out/'outlier_audit.csv',index=False)
    corr=x.iloc[tr].corr();corr.to_csv(out/'training_correlations.csv')
    heatmap(out/'plots/01_correlation.png',corr.to_numpy(),[str(i+1) for i in range(30)],
            'Figure 1. Training Pearson correlations (feature order in data dictionary)',vmin=-1,vmax=1)
    bars(out/'plots/02_classes.png',['Benign','Malignant'],[(y[tr]==0).sum(),y[tr].sum()],
         'Figure 2. Training class distribution','Training records')
    # Every learned transformation is fitted to train only, after split.
    scaler=Standardizer().fit(x.iloc[tr].to_numpy())
    xt,xv=scaler.transform(x.iloc[tr]),scaler.transform(x.iloc[va])
    winners,tuning=tune(xt,y[tr],xv,y[va],config,config['split_seed'])
    pd.DataFrame(tuning).to_csv(out/'validation_search.csv',index=False)
    validation_rows, threshold_rows=[],[]
    for name,w in winners.items():
        pv=w['model'].predict_proba(xv)
        t,curve=choose_threshold(y[va],pv,config['threshold_recall_target'])
        w['threshold']=t
        threshold_rows += [dict(model=name,**r) for r in curve]
        for policy,threshold in [('default',.5),('recall_target',t)]:
            validation_rows.append(dict(model=name,policy=policy,**classification(y[va],pv,threshold)))
    pd.DataFrame(validation_rows).to_csv(out/'validation_metrics.csv',index=False)
    pd.DataFrame(threshold_rows).to_csv(out/'validation_thresholds.csv',index=False)
    # Label-free cluster selection uses training geometry only.
    cluster_rows=[]; cluster_models={}
    for k in config['cluster_k']:
        start=time.perf_counter()
        km=KMeans(k=k,restarts=config['cluster_restarts'],seed=config['split_seed']).fit(xt)
        cluster_models[k]=km
        cluster_rows.append(dict(k=k,fit_seconds=time.perf_counter()-start,inertia=km.inertia_,**cluster_metrics(xt,km.labels_)))
    selected_k=min(cluster_rows,key=lambda r:(-r['silhouette'],r['k']))['k']
    pd.DataFrame(cluster_rows).to_csv(out/'cluster_selection.csv',index=False)
    km=cluster_models[selected_k]
    _,_,vt=np.linalg.svd(xt,full_matrices=False)
    # PCA is visual only, trained only; K-means operates in 30 dimensions.
    projected=xt@vt[:2].T
    scatter_plot(out/'plots/03_clusters.png',projected,km.labels_,
                 f'Figure 3. Training clusters, k={selected_k} (training PCA view)', 'PC1 score','PC2 score')
    pd.DataFrame(xt,columns=FEATURES).assign(cluster=km.labels_).groupby('cluster').mean().to_csv(out/'training_cluster_profiles.csv')
    # Robustness uses ONLY primary development data; no primary test rows reused.
    dev=np.r_[tr,va]; robust=[]
    for seed in config['robustness_seeds']:
        rt,rv,_=split_indices(y[dev],seed,config['train_fraction']/(config['train_fraction']+config['validation_fraction']),
                              1-config['train_fraction']/(config['train_fraction']+config['validation_fraction']))
        rv=np.setdiff1d(np.arange(len(dev)),rt)  # use all remaining development rows
        rs=Standardizer().fit(x.iloc[dev[rt]].to_numpy())
        rx,rz=rs.transform(x.iloc[dev[rt]]),rs.transform(x.iloc[dev[rv]])
        rw,_=tune(rx,y[dev[rt]],rz,y[dev[rv]],config,seed)
        for name,w in rw.items():
            robust.append(dict(seed=seed,model=name,params=json.dumps(w['params']),
                               **classification(y[dev[rv]],w['model'].predict_proba(rz))))
    pd.DataFrame(robust).to_csv(out/'development_robustness.csv',index=False)
    # Feature ablation: fixed selected hyperparameters, all 30 vs mean-only 10; validation only.
    ablation=[]
    for name,w in winners.items():
        for count,label in [(30,'all_30'),(10,'mean_only_10')]:
            cls=LogisticRegression if name=='LR' else MLP
            model=cls(**w['params']).fit(xt[:,:count],y[tr])
            ablation.append(dict(model=name,feature_set=label,**classification(y[va],model.predict_proba(xv[:,:count]))))
    pd.DataFrame(ablation).to_csv(out/'validation_ablation.csv',index=False)
    frozen=dict(status='FROZEN BEFORE TEST INFERENCE',selected_k=selected_k,
                supervised={n:dict(params=w['params'],threshold=w['threshold']) for n,w in winners.items()},
                test_policy='No refit after validation, no selection after test; both fixed thresholds reported')
    write_json(out/'frozen_choices.json',frozen)
    # First test inference, after all choices frozen. All subsequent analysis is descriptive.
    xz=scaler.transform(x.iloc[te])
    test_rows=[];probabilities={};thresholds={};rocseries=[];prseries=[]
    predictions=pd.DataFrame({'source_id':ids[te],'true_malignant':y[te]})
    for name,w in winners.items():
        start=time.perf_counter();p=w['model'].predict_proba(xz);predict_seconds=time.perf_counter()-start
        probabilities[name]=p;thresholds[name]=w['threshold']
        predictions[f'{name}_p_malignant']=p
        predictions[f'{name}_default_pred']=(p>=.5).astype(int)
        predictions[f'{name}_recall_target_pred']=(p>=w['threshold']).astype(int)
        np.savez(out/f'{name}_state.npz',**w['model'].state(),mean=scaler.mean_,scale=scaler.scale_)
        for policy,t in [('default',.5),('recall_target',w['threshold'])]:
            test_rows.append(dict(model=name,policy=policy,fit_seconds=w['fit_seconds'],
                                  predict_seconds=predict_seconds,**classification(y[te],p,t)))
        m=classification(y[te],p,w['threshold'])
        heatmap(out/f'plots/04_confusion_{name}.png',np.array([[m['tn'],m['fp']],[m['fn'],m['tp']]]),
                ['Benign','Malignant'],f'Figure 4{chr(97+list(winners).index(name))}. Test confusion, recall-target policy',counts=True)
        fpr,tpr,rec,prec=ranking_curves(y[te],p)
        rocseries.append((name,fpr,tpr));prseries.append((name,rec,prec))
    majority=float(y[tr].mean()>=.5)
    test_rows.append(dict(model='Majority baseline',policy='default',**classification(y[te],np.full(len(te),majority))))
    pd.DataFrame(test_rows).to_csv(out/'test_metrics.csv',index=False)
    predictions.to_csv(out/'test_predictions.csv',index=False)
    line_plot(out/'plots/05_roc.png',rocseries,'Figure 5. Final test ROC','False positive rate','Malignant recall',unit=True)
    line_plot(out/'plots/06_pr.png',prseries,'Figure 6. Final test precision-recall','Malignant recall','Malignant precision',unit=True)
    line_plot(out/'plots/07_training_loss.png',[(n,np.arange(1,len(w['model'].history_)+1),w['model'].history_) for n,w in winners.items()],
              'Figure 7. Selected models: training objective','Iteration / epoch','Penalized mean BCE')
    cl=km.predict(xz)
    pd.crosstab(pd.Series(cl,name='cluster'),pd.Series(y[te],name='malignant')).to_csv(out/'test_cluster_crosstab.csv')
    write_json(out/'test_cluster_metrics.json',dict(k=selected_k,adjusted_rand=adjusted_rand(y[te],cl),**cluster_metrics(xz,cl)))
    np.savez(out/'KMeans_state.npz',centers=km.centers_,mean=scaler.mean_,scale=scaler.scale_,pca_components=vt[:2])
    pd.DataFrame(bootstrap_comparison(y[te],probabilities,thresholds,config['bootstrap_replicates'])).to_csv(out/'bootstrap_intervals.csv',index=False)
    # Permutation importance on validation, fixed LR; descriptive only, correlated features caveat.
    rng=np.random.default_rng(123); model=winners['LR']['model']
    base=classification(y[va],model.predict_proba(xv))['macro_f1']; importance=[]
    for j,feature in enumerate(FEATURES):
        deltas=[]
        for _ in range(20):
            z=xv.copy();z[:,j]=rng.permutation(z[:,j])
            deltas.append(base-classification(y[va],model.predict_proba(z))['macro_f1'])
        importance.append(dict(feature=feature,macro_f1_drop=float(np.mean(deltas)),repeat_std=float(np.std(deltas,ddof=1))))
    pd.DataFrame(importance).to_csv(out/'validation_permutation_importance.csv',index=False)
    # Re-readable manifest; excludes itself to avoid recursive hashes.
    write_json(out/'run_manifest.json',dict(status='ARTIFICIAL FIXTURE ONLY' if fixture else 'REAL DATA EXPERIMENT COMPLETED',
        python=sys.version,numpy=np.__version__,pandas=pd.__version__,platform=platform.platform(),
        config_sha256=hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),
        files={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob('*')) if p.is_file()}))
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',default='data/raw/wdbc.data')
    parser.add_argument('--out',default='results/primary')
    parser.add_argument('--config',default='config.json')
    args=parser.parse_args()
    run(args.data,args.out,args.config)


if __name__=='__main__':
    main()
