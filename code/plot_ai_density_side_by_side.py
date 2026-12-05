"""Regenerate Figure 1 from the original RQ1 annual CSVs.
Run from the repository root: python code/plot_ai_density_side_by_side.py
"""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument('--density', default='data/RQ1/ai_density_over_time.csv')
p.add_argument('--prevalence', default='data/RQ1/rq1_paper_prevalence_by_year.csv')
p.add_argument('--output', default='results/figure1_ai_density_horizontal.pdf')
a=p.parse_args()
d=pd.read_csv(a.density).sort_values('year')
v=pd.read_csv(a.prevalence).sort_values('year')
assert list(d.year)==list(v.year)==list(range(2011,2026))
assert np.allclose(d.density_per_10k_words,1e4*d.ai_mentions/d.total_words)
assert np.allclose(v.papers_with_ai_percent,100*v.papers_with_ai/v.paper_count)
assert np.allclose(d.papers_with_ai_percent,v.papers_with_ai_percent)
assert (d.paper_count.to_numpy()==v.paper_count.to_numpy()).all()
assert (d.papers_with_ai.to_numpy()==v.papers_with_ai.to_numpy()).all()
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10.5,'axes.titlesize':11,'axes.labelsize':10.5,'xtick.labelsize':10,'ytick.labelsize':10,'pdf.fonttype':42,'ps.fonttype':42})
fig,axes=plt.subplots(1,2,figsize=(7.05,2.55),sharex=True,layout='constrained')
for ax,df,key,title,label,lim,ticks in [
    (axes[0],d,'density_per_10k_words','(a) AI mention density','Mentions per 10,000 words',(0,22),range(0,21,5)),
    (axes[1],v,'papers_with_ai_percent','(b) Papers mentioning AI','Papers with AI mention (%)',(0,100),range(0,101,20))]:
    ax.plot(df.year,df[key],marker='o',markersize=3.5,linewidth=1.5)
    ax.set_title(title,pad=6)
    ax.set_xlabel('Year')
    ax.set_ylabel(label)
    ax.set_ylim(*lim)
    ax.set_yticks(list(ticks))
    ax.set_xticks([2011,2015,2019,2023,2025])
    ax.set_xlim(2010.6,2025.4)
    ax.grid(axis='y',alpha=.3)
    ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
fig.savefig(out)
fig.savefig(out.with_suffix('.png'),dpi=300)
plt.close(fig)
print(f'Saved {out} and {out.with_suffix(".png")}')
