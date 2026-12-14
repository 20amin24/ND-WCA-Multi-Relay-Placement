import os, json, numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare, rankdata
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from relay_all import holm_adjust
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","results_v2")
rows=[json.loads(l) for l in open(f"{OUT}/main_runs.jsonl")]
df=pd.DataFrame(rows); curves=df.pop('curve')
algs=list(dict.fromkeys(df.alg))
sc=df.groupby(['K','seed','alg']).score.mean().unstack('alg')[algs]
sc.to_csv(f"{OUT}/scenario_means.csv")
print("n scenarios",len(sc))
summ=pd.DataFrame({'mean':sc.mean(),'std_across_scen':sc.std(),'mean_rank':sc.rank(axis=1,ascending=False).mean(),
  'wins':(sc.rank(axis=1,ascending=False)==1).sum()}).sort_values('mean_rank')
for m in ['minR','sumR','jain','served']:
    summ[m]=df.groupby('alg')[m].mean()
print(summ.round(4)); summ.to_csv(f"{OUT}/summary.csv")
for K in (4,6):
    print('K',K); print(sc.loc[K].mean().sort_values(ascending=False).round(4))
print('Friedman',friedmanchisquare(*[sc[a].values for a in algs]))
# scenario-level paired Wilcoxon (n=20) vs ND-WCA
def cmp(ref, others):
    res=[]
    for o in others:
        d=sc[ref]-sc[o]
        p=wilcoxon(sc[ref],sc[o]).pvalue if (d!=0).any() else 1.0
        res.append(dict(ref=ref,other=o,mean_diff=d.mean(),wins=int((d>0).sum()),losses=int((d<0).sum()),p=p))
    r=pd.DataFrame(res); r['p_holm']=holm_adjust(r.p.values); return r
r1=cmp('ND-WCA',[a for a in algs if a!='ND-WCA']); print(r1.round(5)); r1.to_csv(f"{OUT}/wilcoxon_scenario_level.csv",index=False)
# run-level paired Wilcoxon per scenario: ND-WCA vs WCA (same d*), and ND-WCA(1e-3) vs WCA(1e-3)
pairs=[('ND-WCA','WCA'),('ND-WCA(d0=1e-3)','WCA(d0=1e-3)'),('ND-WCA','DE'),('ND-WCA','CMA-ES')]
rr=[]
for a,b in pairs:
    for (K,sd),g in df.groupby(['K','seed']):
        x=g[g.alg==a].sort_values('run').score.values; y=g[g.alg==b].sort_values('run').score.values
        d=x-y; p=wilcoxon(x,y).pvalue if (d!=0).any() else 1.0
        rr.append(dict(a=a,b=b,K=K,seed=sd,diff=d.mean(),p=p))
rr=pd.DataFrame(rr)
for (a,b),g in rr.groupby(['a','b']):
    ph=holm_adjust(g.p.values)
    print(a,'vs',b,': scen sig(raw p<.05):',int((g.p<.05).sum()),'/',len(g),' after Holm:',int((ph<.05).sum()),' ND better in',int((g['diff']>0).sum()))
rr.to_csv(f"{OUT}/wilcoxon_run_level.csv",index=False)
# convergence
cv=pd.DataFrame(list(curves)); cv['alg']=df.alg.values
from relay_v2 import CURVE_IDX
mc=cv.groupby('alg').mean()
plt.figure(figsize=(6,4))
for a in ['ND-WCA','WCA','ND-WCA(d0=1e-3)','PSO','DE','CMA-ES','HHO']:
    plt.plot(CURVE_IDX+1,mc.loc[a].values,label=a)
plt.xscale('log'); plt.xlabel('FEs'); plt.ylabel('best score'); plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{OUT}/fig_convergence.png",dpi=200)
plt.figure(figsize=(7,3.5)); plt.boxplot([sc[a] for a in summ.index],tick_labels=list(summ.index)); plt.xticks(rotation=60,fontsize=7); plt.ylabel('scenario-mean score'); plt.tight_layout(); plt.savefig(f"{OUT}/fig_box.png",dpi=200)
print(df.groupby('K').served.mean())
