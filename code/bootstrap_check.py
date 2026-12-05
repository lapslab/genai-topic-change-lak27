#!/usr/bin/env python3
"""Baseline-only resampling benchmark for LAK27. Run locally; inspect and approve
analysis with coauthor. Requires the exact submitted metadata and model environment.
This is an analysis utility, not manuscript prose.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

# Mapping from the original saved k=7 vs k=6 log (Aug 30).
EXPECTED={0:('Social Learning',14,0.1313),1:('Outcome Prediction',38,0.0692),2:('Dashboards & Theory',26,0.0324),3:('SRL & Study Strategies',45,0.0438),4:('Automated Feedback',51,0.1238),5:('Multimodal Analytics',21,0.0693)}

def distances(a,b):
    a=np.asarray(a,dtype=np.float64); b=np.asarray(b,dtype=np.float64)
    norms=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    if np.any(norms==0): raise ValueError('Zero centroid norm')
    return np.clip(1-np.sum(a*b,axis=-1)/norms,0,2)

def benchmark(base,recent,draws,rng):
    reference=base.mean(axis=0)
    observed=float(distances(recent.mean(axis=0),reference))
    null=np.empty(draws)
    for start in range(0,draws,100):
        end=min(start+100,draws)
        idx=rng.integers(0,len(base),size=(end-start,len(recent)))
        null[start:end]=distances(base[idx].mean(axis=1),reference)
    p=(1+np.count_nonzero(null>=observed))/(draws+1)
    return observed,null,p

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata', default='data/RQ1/merged_lak11_25.csv')
    parser.add_argument('--saved-npz',help='Optional original NPZ with doi, embeddings, cluster_ids arrays; DOIs must match metadata.')
    parser.add_argument('--draws',type=int,default=10000)
    parser.add_argument('--output',default='data/RQ2/bootstrap_semantic_shift.csv')
    args=parser.parse_args()
    if args.draws<1000: raise SystemExit('Use at least 1,000 draws (default 10,000).')
    df=pd.read_csv(args.metadata)
    df['year']=pd.to_numeric(df.year,errors='raise').astype(int)
    if len(df)!=936: raise SystemExit(f'Expected 936 metadata records; got {len(df)}')
    df=df.loc[df.abstract.fillna('').astype(str).str.strip().ne('')].copy().reset_index(drop=True)
    if len(df)!=934 or not df.year.between(2011,2025).all(): raise SystemExit('Corpus mismatch: expected 934 abstracts from 2011–2025.')
    if df.doi.isna().any() or df.doi.duplicated().any(): raise SystemExit('Missing/duplicate DOI: verify corpus.')
    if args.saved_npz:
        z=np.load(args.saved_npz,allow_pickle=False)
        ids=z['doi'].astype(str)
        if len(set(ids))!=len(ids) or set(ids)!=set(df.doi.astype(str)): raise SystemExit('NPZ DOI set mismatch.')
        order={v:i for i,v in enumerate(ids)}
        idx=[order[v] for v in df.doi.astype(str)]
        X=z['embeddings'][idx]; labels=z['cluster_ids'][idx]
    else:
        from sentence_transformers import SentenceTransformer
        from sklearn.cluster import KMeans
        model=SentenceTransformer('all-MiniLM-L6-v2')
        X=model.encode(df.abstract.astype(str).tolist(),normalize_embeddings=True,show_progress_bar=True)
        labels=KMeans(n_clusters=6,random_state=42,n_init=20).fit_predict(X)
    X=np.asarray(X,dtype=np.float64); labels=np.asarray(labels)
    if X.shape!=(934,384) or labels.shape!=(934,) or set(labels)!=set(EXPECTED): raise SystemExit('Unexpected embeddings or labels.')
    if not np.isfinite(X).all() or not np.allclose(np.linalg.norm(X,axis=1),1,atol=1e-4): raise SystemExit('Embeddings not finite or unit normalized.')
    yrs=df.year.to_numpy(); groups=[]
    for c,(name,n,shift) in EXPECTED.items():
        base=X[(labels==c)&(yrs<=2021)]
        recent=X[(labels==c)&(yrs>=2024)]
        obs=float(distances(base.mean(axis=0),recent.mean(axis=0)))
        print(f'{c} {name}: baseline n={len(base)}, recent n={len(recent)}, shift={obs:.6f} (accepted {shift:.4f})')
        if len(recent)!=n or abs(obs-shift)>0.000051:
            raise SystemExit('Reproduction check failed. Do not report bootstrap results; inspect the original model, preprocessing and cluster assignments.')
        groups.append((c,name,base,recent))
    rows=[]; nulls={}
    for c,name,base,recent in groups:
        obs,null,p=benchmark(base,recent,args.draws,np.random.default_rng(20261202+c))
        q025,q95,q975=np.quantile(null,[.025,.95,.975])
        rows.append(dict(cluster_id=c,topic=name,n_baseline=len(base),n_recent=len(recent),observed_shift=obs,null_mean=null.mean(),null_q025=q025,null_q95=q95,null_q975=q975,upper_tail_p=p,draws=args.draws))
        nulls[str(c)]=null
    # Holm adjustment for the six exploratory one-sided comparisons.
    p=np.array([r['upper_tail_p'] for r in rows]); order=np.argsort(p); adj=np.empty(len(p))
    adj[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    for r,q in zip(rows,adj): r['holm_adjusted_p']=q
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out,index=False)
    np.savez_compressed(out.with_suffix('.npz'),**nulls)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f'Wrote {out} and {out.with_suffix(".npz")}. Conditional on fixed clustering and empirical baseline; not a causal test or a confidence interval for observed shift.')

if __name__=='__main__': main()
