import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.models import Standardizer, LogisticRegression, MLP, KMeans
from src.metrics import classification, choose_threshold, cluster_metrics, adjusted_rand, bootstrap_comparison
from src.experiment import load_data, split_indices, run


class CoreChecks(unittest.TestCase):
    def test_split_disjoint_stratified_reproducible(self):
        y=np.r_[np.zeros(357,int),np.ones(212,int)]
        a=split_indices(y,42);b=split_indices(y,42)
        self.assertEqual([len(v) for v in a],[397,84,88])
        for x,z in zip(a,b):np.testing.assert_array_equal(x,z)
        self.assertEqual(len(set(np.concatenate(a))),569)
        self.assertFalse(set(a[0])&set(a[1]) or set(a[0])&set(a[2]) or set(a[1])&set(a[2]))

    def test_scaler_does_not_learn_validation(self):
        train=np.array([[0.,2.],[2.,2.]])
        scaler=Standardizer().fit(train)
        before=scaler.mean_.copy()
        scaler.transform(np.array([[999.,999.]]))
        np.testing.assert_array_equal(scaler.mean_,before)
        np.testing.assert_allclose(scaler.transform(train).mean(axis=0),0)

    def test_metrics_against_hand_calculation(self):
        m=classification(np.array([0,0,1,1]),np.array([.1,.8,.7,.9]))
        self.assertEqual([m[k] for k in ['tn','fp','fn','tp']],[1,1,0,2])
        self.assertAlmostEqual(m['accuracy'],.75)
        self.assertAlmostEqual(m['precision'],2/3)
        self.assertAlmostEqual(m['recall'],1)
        self.assertAlmostEqual(m['f1'],.8)
        self.assertAlmostEqual(m['macro_f1'],(.8+2/3)/2)
        self.assertAlmostEqual(m['roc_auc'],.75)
        self.assertAlmostEqual(m['average_precision'],5/6)

    def test_tied_ranking_metrics(self):
        m=classification(np.array([0,1,0,1]),np.full(4,.5))
        self.assertAlmostEqual(m['roc_auc'],.5)
        self.assertAlmostEqual(m['average_precision'],.5)
        self.assertEqual(m['fn'],0)

    def test_lr_finite_difference_gradient(self):
        rng=np.random.default_rng(8);x=rng.normal(size=(7,4));x[:,-1]=1
        y=np.array([0,1,0,1,0,1,1]);w=rng.normal(size=4)
        model=LogisticRegression(l2=.03);_,g=model.objective_gradient(x,y,w)
        numerical=[];eps=1e-6
        for j in range(4):
            a=w.copy();b=w.copy();a[j]+=eps;b[j]-=eps
            numerical.append((model.objective_gradient(x,y,a)[0]-model.objective_gradient(x,y,b)[0])/(2*eps))
        np.testing.assert_allclose(g,numerical,atol=1e-7,rtol=1e-5)

    def test_ann_finite_difference_gradient(self):
        rng=np.random.default_rng(2);x=rng.normal(size=(8,3));y=np.array([0,1]*4)
        model=MLP(hidden=4,l2=.02,seed=9);model.initialize(3)
        _,grad=model.objective_gradient(x,y);eps=1e-6
        for param,g in zip(model.params_,grad):
            for idx in np.ndindex(param.shape):
                value=param[idx];param[idx]=value+eps;a=model.objective_gradient(x,y)[0]
                param[idx]=value-eps;b=model.objective_gradient(x,y)[0];param[idx]=value
                self.assertAlmostEqual(g[idx],(a-b)/(2*eps),places=6)

    def test_lr_recovers_linear_boundary(self):
        rng=np.random.default_rng(4);x=rng.normal(size=(120,2));y=(x[:,0]+x[:,1]>0).astype(int)
        model=LogisticRegression(l2=.001).fit(x,y)
        self.assertGreater(classification(y,model.predict_proba(x))['accuracy'],.97)
        self.assertLess(model.history_[-1],model.history_[0])
        self.assertTrue(model.converged_)

    def test_ann_learns_nonlinear_xor(self):
        x=np.array([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]])
        y=np.array([0,1,1,0])
        model=MLP(hidden=8,l2=.0001,epochs=1200,learning_rate=.01,seed=3).fit(x,y)
        self.assertEqual(classification(y,model.predict_proba(x))['accuracy'],1)
        self.assertLess(model.history_[-1],model.history_[0])

    def test_kmeans_and_cluster_metrics(self):
        x=np.array([[0.,0.],[0.,1.],[10.,0.],[10.,1.]])
        km=KMeans(k=2,seed=3).fit(x)
        self.assertAlmostEqual(km.inertia_,1.)
        self.assertAlmostEqual(adjusted_rand([0,0,1,1],km.labels_),1.)
        scores=cluster_metrics(x,km.labels_)
        self.assertGreater(scores['silhouette'],.89)
        self.assertAlmostEqual(scores['davies_bouldin'],.1)
        np.testing.assert_array_equal(km.labels_,km.predict(x))

    def test_threshold_uses_validation_constraint(self):
        y=np.array([0,0,1,1]);p=np.array([.1,.4,.3,.9])
        t,_=choose_threshold(y,p,1.)
        self.assertEqual(t,.3)
        self.assertEqual(classification(y,p,t)['recall'],1.)

    def test_paired_bootstrap_identical_predictions(self):
        y=np.array([0,0,1,1]);p=np.array([.1,.4,.3,.9])
        rows=bootstrap_comparison(y,{'ANN':p,'LR':p},{'ANN':.5,'LR':.5},30)
        for r in rows:
            if r['comparison'].startswith('ANN minus'):
                self.assertEqual((r['low'],r['high']),(0.,0.))

    def test_loader_artificial_schema_and_missing_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'results'
            with self.assertRaises(FileNotFoundError):run(Path(tmp)/'absent.data',out,'config.json')
            self.assertFalse(out.exists())
            import pandas as pd
            rng=np.random.default_rng(404)
            artificial=pd.DataFrame(rng.uniform(.1,2,(569,30)))
            artificial.insert(0,'diagnosis',['M']*212+['B']*357)
            artificial.insert(0,'id',[f'ARTIFICIAL-{i}' for i in range(569)])
            file=Path(tmp)/'artificial-schema-only.data';artificial.to_csv(file,index=False,header=False)
            x,y,ids,audit=load_data(file)
            self.assertEqual((x.shape,int(y.sum())),((569,30),212))
            self.assertEqual(audit['exact_predictor_duplicates_removed'],0)
            # Same-class copy is deduplicated; conflicting-label copy is rejected.
            artificial.iloc[1,2:]=artificial.iloc[0,2:].to_numpy()
            artificial.to_csv(file,index=False,header=False)
            self.assertEqual(load_data(file)[3]['exact_predictor_duplicates_removed'],1)
            artificial.iloc[213,2:]=artificial.iloc[0,2:].to_numpy()
            artificial.to_csv(file,index=False,header=False)
            with self.assertRaisesRegex(ValueError,'conflicting'):load_data(file)

    def test_full_pipeline_artificial_fixture_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp);cfg=json.loads(Path('config.json').read_text())
            cfg.update(lr_l2=[.01],mlp_hidden=[6],mlp_l2=[.01],mlp_epochs=40,
                       cluster_k=[2,3],cluster_restarts=2,bootstrap_replicates=20,robustness_seeds=[7])
            (tmp/'fixture_config.json').write_text(json.dumps(cfg))
            result=run(None,tmp/'fixture',tmp/'fixture_config.json',fixture=True)
            self.assertEqual(json.loads((result/'run_manifest.json').read_text())['status'],'ARTIFICIAL FIXTURE ONLY')
            self.assertTrue((result/'test_metrics.csv').is_file())
            self.assertTrue((result/'plots/05_roc.png').is_file())
            with self.assertRaises(FileExistsError):run(None,result,tmp/'fixture_config.json',fixture=True)


if __name__=='__main__':unittest.main(verbosity=2)
