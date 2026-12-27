"""Prepare ML-1M Top-K data using the protocol in ReChorus' official notebook.

Run: python prepare_data.py --archive /path/to/ml-1m.zip
Only general recommendation columns are exported. See preparation guide for deviations.
"""
import argparse
import ast
import hashlib
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'ReChorus/data'


def prepare(archive):
    with zipfile.ZipFile(archive) as z:
        with z.open('ml-1m/ratings.dat') as f:
            df = pd.read_csv(f, sep='::', engine='python',
                             names=['user_id', 'item_id', 'rating', 'time'])
        # Preserve the original dataset's documentation alongside processed data.
        (ROOT / 'MovieLens-original-README.txt').write_bytes(z.read('ml-1m/README'))
    df = df.loc[df.rating >= 4].copy()
    while True:
        old = len(df)
        uc, ic = df.user_id.value_counts(), df.item_id.value_counts()
        df = df.loc[df.user_id.isin(uc[uc >= 5].index) & df.item_id.isin(ic[ic >= 5].index)].copy()
        if len(df) == old:
            break
    # UTC makes day boundaries reproducible across computers.
    ts = pd.to_datetime(df.time, unit='s', utc=True)
    day = (ts.dt.floor('D') - ts.dt.floor('D').min()).dt.days
    a, b = int(day.max() * .8), int(day.max() * .9)
    splits = {'train': df.loc[day <= a].copy(),
              'dev': df.loc[(day > a) & (day <= b)].copy(),
              'test': df.loc[day > b].copy()}
    train = splits['train']
    for phase in ('dev', 'test'):
        t = splits[phase]
        splits[phase] = t.loc[t.user_id.isin(train.user_id) & t.item_id.isin(train.item_id)].copy()
    # The notebook sorts original string IDs; keep that ordering here too.
    um = {v: i+1 for i, v in enumerate(sorted(train.user_id.unique(), key=str))}
    im = {v: i+1 for i, v in enumerate(sorted(train.item_id.unique(), key=str))}
    for t in splits.values():
        t['user_id'] = t.user_id.map(um)
        t['item_id'] = t.item_id.map(im)
    all_df = pd.concat(splits.values())
    clicked = all_df.groupby('user_id').item_id.agg(set).to_dict()
    items = np.arange(1, len(im)+1)
    target = DATA / 'ML_1MTOPK'
    target.mkdir(exist_ok=True)
    for phase, t in splits.items():
        t = t.sort_values(['user_id', 'time']).copy()
        cols = ['user_id', 'item_id', 'time']
        if phase != 'train':
            rng = np.random.RandomState(1 if phase == 'dev' else 2)
            pools = {u: np.setdiff1d(items, list(clicked[u])) for u in t.user_id.unique()}
            t['neg_items'] = [rng.choice(pools[u], 99, replace=False).tolist() for u in t.user_id]
            cols += ['neg_items']
        t[cols].to_csv(target / (phase+'.csv'), sep='\t', index=False)
    (target / 'id_mapping.json').write_text(json.dumps({'users': {str(k):v for k,v in um.items()},
            'items': {str(k):v for k,v in im.items()}}, indent=2), encoding='utf-8')


def audit():
    result = {}
    for name in ('Grocery_and_Gourmet_Food', 'ML_1MTOPK'):
        folder = DATA / name
        if not (folder/'train.csv').exists():
            continue
        splits = {p: pd.read_csv(folder/(p+'.csv'), sep='\t') for p in ('train','dev','test')}
        all_df = pd.concat(splits.values())
        clicked = all_df.groupby('user_id').item_id.agg(set).to_dict()
        item_set = set(all_df.item_id)
        record = {'users': int(all_df.user_id.nunique()), 'items': int(all_df.item_id.nunique()),
                  'interactions': len(all_df), 'splits': {}, 'sha256': {}}
        for phase, t in splits.items():
            assert not t[['user_id','item_id','time']].isna().any().any()
            assert t.user_id.min() >= 1 and t.item_id.min() >= 1
            r = {'rows': len(t), 'unique_users': int(t.user_id.nunique())}
            if 'neg_items' in t:
                counts, duplicate_rows, overlaps = set(), 0, 0
                for u, raw in zip(t.user_id, t.neg_items):
                    neg = ast.literal_eval(raw)
                    counts.add(len(neg))
                    assert set(neg) <= item_set
                    duplicate_rows += len(set(neg)) != len(neg)
                    overlaps += bool(set(neg) & clicked[u])
                r.update(negative_counts=sorted(counts), duplicate_negative_rows=int(duplicate_rows),
                         positive_overlap_rows=int(overlaps))
                assert overlaps == 0
            record['splits'][phase] = r
            record['sha256'][phase] = hashlib.sha256((folder/(phase+'.csv')).read_bytes()).hexdigest()
        # Check positive interaction pairs do not overlap across splits.
        pairs = {p:set(zip(t.user_id,t.item_id)) for p,t in splits.items()}
        record['cross_split_positive_overlaps'] = {a+'_'+b: len(pairs[a]&pairs[b])
                       for a,b in [('train','dev'),('train','test'),('dev','test')]}
        result[name] = record
    (ROOT/'data_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path)
    args = parser.parse_args()
    if args.archive:
        prepare(args.archive)
    audit()
