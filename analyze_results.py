"""Validate all 18 main runs, aggregate statistics, and draw publication-style plots."""
import json
import argparse
from pathlib import Path
import shutil
from statistics import mean,stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent
DATASETS=['Grocery_and_Gourmet_Food','ML_1MTOPK']
MODELS=['GFormer','LightGCN','BUIR']
METRICS=['HR@10','NDCG@10','HR@20','NDCG@20']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'results',
                        help='Directory containing main/ and ablation/ logs')
    source=parser.parse_args().input
    rows=[json.loads(p.read_text(encoding='utf8')) for p in (source/'main').glob('*/result.json')]
    assert len(rows)==18,f'Need 18 completed main runs, got {len(rows)}'
    keys={(r['dataset'],r['model'],r['seed']) for r in rows}
    assert keys=={(d,m,s) for d in DATASETS for m in MODELS for s in range(3)}
    summary=[]
    for d in DATASETS:
        for m in MODELS:
            group=[r for r in rows if r['dataset']==d and r['model']==m]
            for r in group:
                folder=source/'main'/f'{d}_{m}_full_seed{r["seed"]}'
                history=json.loads((folder/'history.json').read_text(encoding='utf8'))
                expected=max(range(len(history)),key=lambda i:history[i]['dev']['NDCG@20'])+1
                assert r['best_epoch']==expected
                assert abs(history[expected-1]['dev']['NDCG@20']-r['dev']['NDCG@20'])<1e-10
            summary.append({'dataset':d,'model':m,'n':3,
                'metrics':{k:{'mean':mean(r['test'][k] for r in group),
                              'std':stdev(r['test'][k] for r in group)} for k in METRICS},
                'train_seconds':mean(r['training_seconds'] for r in group),
                'epochs':[r['best_epoch'] for r in sorted(group,key=lambda x:x['seed'])],
                'parameters':group[0]['parameters']})
    ablation=[json.loads(p.read_text(encoding='utf8')) for p in (source/'ablation').glob('*/result.json')]
    assert {r['ablation'] for r in ablation}=={'random_mask','no_position'}
    stats={'main':summary,'ablation':ablation,'runs':rows,'std_definition':'sample standard deviation, ddof=1'}
    (ROOT/'results_summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf8')
    figs=ROOT/'figures'; figs.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'savefig.dpi':180})
    colors=['#176b91','#dd8d35','#7b6da8']
    fig,axs=plt.subplots(1,2,figsize=(9,3.3))
    for ax,d,label in zip(axs,DATASETS,['Amazon Grocery','MovieLens-1M']):
        x=np.arange(2)
        for j,m in enumerate(MODELS):
            r=next(r for r in summary if r['dataset']==d and r['model']==m)
            vals=[r['metrics'][k]['mean'] for k in ['HR@20','NDCG@20']]
            errs=[r['metrics'][k]['std'] for k in ['HR@20','NDCG@20']]
            ax.bar(x+(j-1)*.24,vals,.24,label=m,color=colors[j],yerr=errs,capsize=3)
        ax.set_xticks(x,['HR@20','NDCG@20']); ax.set_title(label); ax.set_ylim(0,1)
        ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True)
    axs[0].legend(frameon=False,fontsize=8); fig.tight_layout(); fig.savefig(figs/'main_metrics.png'); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9,3.3))
    for ax,d,label in zip(axs,DATASETS,['Amazon Grocery (seed 0)','MovieLens-1M (seed 0)']):
        for m,color in zip(MODELS,colors):
            h=json.loads((source/'main'/f'{d}_{m}_full_seed0/history.json').read_text(encoding='utf8'))
            ax.plot([r['epoch'] for r in h],[r['dev']['NDCG@20'] for r in h],label=m,color=color)
        ax.set_xlabel('Full-batch optimizer updates'); ax.set_ylabel('Validation NDCG@20')
        ax.set_title(label); ax.grid(alpha=.18); ax.set_ylim(bottom=0)
    axs[0].legend(frameon=False,fontsize=8); fig.tight_layout(); fig.savefig(figs/'dev_curves.png'); plt.close(fig)
    full=next(r for r in rows if r['dataset']==DATASETS[0] and r['model']=='GFormer' and r['seed']==0)
    variants=[full]+[next(r for r in ablation if r['ablation']==a) for a in ['random_mask','no_position']]
    fig,ax=plt.subplots(figsize=(7.5,2.8)); x=np.arange(3)
    for j,k in enumerate(['HR@20','NDCG@20']):
        ax.bar(x+(j-.5)*.32,[r['test'][k] for r in variants],.32,label=k,color=colors[j])
    ax.set_xticks(x,['Full GFormer','Uniform masking','No global position'])
    ax.set_ylim(0,1); ax.set_title('Amazon ablations (seed 0; exploratory)')
    ax.legend(frameon=False,ncol=2); ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(figs/'ablation.png'); plt.close(fig)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
