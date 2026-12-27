"""Run ReChorus models using CourseRunner; writes logs, checkpoints and JSON.

Examples:
 python run_experiments.py --models GFormer LightGCN BUIR --seeds 0 1 2
 python run_experiments.py --models GFormer --ablation random_mask
"""
import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'ReChorus/src'
sys.path.insert(0,str(SRC))
from helpers.BaseReader import BaseReader
from helpers.CourseRunner import CourseRunner
from models.general.GFormer import GFormer
from models.general.LightGCN import LightGCN
from models.general.BUIR import BUIR
from models.general.BPRMF import BPRMF

MODELS={c.__name__:c for c in (GFormer,LightGCN,BUIR,BPRMF)}


def run_one(model_name,dataset,seed,config,outdir,ablation='full'):
    name=f'{dataset}_{model_name}_{ablation}_seed{seed}'
    folder=outdir/name
    if (folder/'result.json').exists():
        old=json.loads((folder/'result.json').read_text(encoding='utf8'))
        if old['config']!=config or old['ablation']!=ablation:
            raise RuntimeError('Existing result has different configuration; choose a new output directory')
        return old
    folder.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',
        handlers=[logging.FileHandler(folder/'train.log',encoding='utf8'),logging.StreamHandler()],force=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(config['threads'])
    torch.use_deterministic_algorithms(True)
    cls=MODELS[model_name]
    parser=argparse.ArgumentParser()
    BaseReader.parse_data_args(parser)
    CourseRunner.parse_runner_args(parser)
    cls.parse_model_args(parser)
    args=parser.parse_args([])
    for k,v in config.items(): setattr(args,k,v)
    args.path=str(ROOT/'ReChorus/data'); args.dataset=dataset
    args.random_seed=seed
    args.device=torch.device('cpu'); args.train=1; args.buffer=0
    args.log_file=str(folder/'train.log'); args.model_path=str(folder/'best.pt')
    args.metric='NDCG,HR'; args.topk='10,20'; args.main_metric='NDCG@20'
    args.test_epoch=-1; args.check_epoch=0; args.ablation=ablation
    started=time.perf_counter()
    corpus=BaseReader(args)
    model=cls(args,corpus).to(args.device)
    data={phase:cls.Dataset(model,corpus,phase) for phase in ('train','dev','test')}
    for d in data.values(): d.prepare()
    runner=CourseRunner(args)
    logging.info('MODEL=%s DATASET=%s SEED=%d ABLATION=%s CONFIG=%s',model_name,dataset,seed,ablation,config)
    history=[]; best=-float('inf'); best_epoch=0
    train_seconds=0
    for epoch in range(1,args.epoch+1):
        ts=time.perf_counter()
        loss=runner.fit(data['train'],epoch)
        train_seconds+=time.perf_counter()-ts
        if hasattr(model,'clear_cache'): model.clear_cache()
        dev=runner.evaluate(data['dev'],[10,20],['NDCG','HR'])
        record={'epoch':epoch,'loss':loss,'dev':dev,'seconds':time.perf_counter()-ts,
                'components':getattr(model,'last_components',{})}
        history.append(record)
        if dev['NDCG@20']>best:
            best=dev['NDCG@20']; best_epoch=epoch; model.save_model()
        logging.info('Epoch %d loss=%.6f dev=%s seconds=%.2f best_epoch=%d',epoch,loss,dev,record['seconds'],best_epoch)
        (folder/'history.json').write_text(json.dumps(history,ensure_ascii=False,indent=2),encoding='utf8')
        if epoch-best_epoch>=args.early_stop: break
    model.load_state_dict(torch.load(args.model_path,map_location='cpu',weights_only=True))
    if hasattr(model,'clear_cache'): model.clear_cache()
    final_dev=runner.evaluate(data['dev'],[10,20],['NDCG','HR'])
    test=runner.evaluate(data['test'],[10,20],['NDCG','HR'])
    result={'model':model_name,'dataset':dataset,'seed':seed,'ablation':ablation,'config':config,
        'best_epoch':best_epoch,'epochs_run':len(history),'dev':final_dev,'test':test,
        'training_seconds':train_seconds,'total_seconds':time.perf_counter()-started,
        'parameters':sum(p.numel() for p in model.parameters()),'environment':{'python':platform.python_version(),
        'torch':torch.__version__,'numpy':np.__version__,'pandas':pd.__version__,'device':'cpu'},
        'data_sha256':{p:hashlib.sha256((Path(args.path)/dataset/(p+'.csv')).read_bytes()).hexdigest()
                       for p in ('train','dev','test')}}
    (folder/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    logging.info('FINAL %s',result)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--models',nargs='+',choices=list(MODELS),default=['GFormer','LightGCN','BUIR'])
    p.add_argument('--datasets',nargs='+',default=['Grocery_and_Gourmet_Food','ML_1MTOPK'])
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--lr',type=float,default=.01)
    p.add_argument('--emb-size',type=int,default=16)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--patience',type=int,default=15)
    p.add_argument('--ablation',choices=['full','random_mask','no_position'],default='full')
    p.add_argument('--out',type=Path,default=ROOT/'experiments/main')
    a=p.parse_args()
    config={'epoch':a.epochs,'lr':a.lr,'emb_size':a.emb_size,'n_layers':2,'threads':a.threads,
        'early_stop':a.patience,'l2':1e-6,'batch_size':0,'eval_batch_size':512,'num_workers':0,
        'anchor_count':8,'ssl_nodes':256,'gformer_reg':1e-4,'ssl_weight':1.,'independence_weight':.001}
    results=[]
    for dataset in a.datasets:
        for model in a.models:
            for seed in a.seeds:
                results.append(run_one(model,dataset,seed,config,a.out,a.ablation if model=='GFormer' else 'full'))
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')

if __name__=='__main__': main()
