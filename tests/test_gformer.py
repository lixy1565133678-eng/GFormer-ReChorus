"""Meaningful regression checks for the port, graph boundary and metrics."""
import argparse
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import numpy as np
import pandas as pd
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ReChorus/src'))
from models.general.GFormer import GFormer
from helpers.BaseRunner import BaseRunner


def model_and_corpus():
    np.random.seed(7); torch.manual_seed(7); torch.set_num_threads(2)
    # Holdout pair (1,6) deliberately absent from training graph.
    df=pd.DataFrame({'user_id':[1,1,2,2,3,3,4,4],
                     'item_id':[1,2,2,3,3,4,4,5], 'time':range(8)})
    corpus=SimpleNamespace(n_users=5,n_items=7,data_df={'train':df},
             train_clicked_set={u:set(t.item_id) for u,t in df.groupby('user_id')})
    p=argparse.ArgumentParser(); GFormer.parse_model_args(p)
    args=p.parse_args([]); args.device=torch.device('cpu')
    args.model_path='unused.pt'; args.anchor_count=4
    return GFormer(args,corpus),corpus


class PortTests(unittest.TestCase):
    def test_train_only_graph_and_padding(self):
        model,c=model_and_corpus(); a=model.full_adj.to_dense()
        self.assertEqual(a[1,model.user_num+6].item(),0)
        self.assertEqual(a[1,model.user_num+1].item()>0,True)
        self.assertTrue(torch.equal(a,a.T))
        self.assertEqual(a[0].sum().item(),0)
        self.assertEqual(a[model.user_num].sum().item(),0)

    def test_factored_position_matches_explicit_per_node(self):
        model,c=model_and_corpus(); model.refresh_anchors()
        x=torch.randn(model.n_nodes,16)
        pnn=model.network.pnnLayers[0]
        anchors=x[model.anchor_ids]
        msg=anchors[None,:,:]*model.anchor_weights.T[:,:,None]
        own=x[:,None,:].expand(-1,len(anchors),-1)
        expected=pnn.linear_hidden(torch.cat([msg,own],dim=-1)).mean(1)
        actual=pnn(model._handler(),x)
        torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)

    def test_loss_gradients_and_checkpoint_scores(self):
        model,c=model_and_corpus(); model.refresh_anchors(); model.train()
        u=torch.tensor([1,2,3,4]); p=torch.tensor([1,2,3,4]); n=torch.tensor([6,6,6,6])
        loss=model.training_loss(u,p,n); self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(model.network.gtLayers.qTrans.grad.abs().sum().item(),0)
        self.assertGreater(model.network.pnnLayers[0].linear_hidden.weight.grad.abs().sum().item(),0)
        opt=torch.optim.Adam(model.parameters(),lr=.01); opt.step()
        model.eval(); model.clear_cache()
        feed={'user_id':u,'item_id':torch.stack([p,n],dim=1)}
        with torch.no_grad(): before=model(feed)['prediction'].clone()
        state=copy.deepcopy(model.state_dict())
        other,_=model_and_corpus(); other.load_state_dict(state); other.eval()
        with torch.no_grad(): after=other(feed)['prediction']
        torch.testing.assert_close(before,after)
        with torch.no_grad(): again=model(feed)['prediction']
        torch.testing.assert_close(before,again)

    def test_metric_ties_and_known_ranks(self):
        # ReChorus uses pessimistic ranks for ties: ranks 1,2,3 respectively.
        scores=np.array([[3,2,1],[2,2,1],[1,2,3]],dtype=float)
        values=BaseRunner.evaluate_method(scores,[1,2],['HR','NDCG'])
        self.assertAlmostEqual(values['HR@1'],1/3)
        self.assertAlmostEqual(values['HR@2'],2/3)
        self.assertAlmostEqual(values['NDCG@2'],(1+1/np.log2(3))/3)

    def test_ablation_forward_and_gradients(self):
        for variant in ('random_mask','no_position'):
            model,c=model_and_corpus(); model.ablation=variant
            if variant=='no_position': model.network.pnnLayers=torch.nn.Sequential()
            model.refresh_anchors()
            loss=model.training_loss(torch.tensor([1,2]),torch.tensor([1,2]),torch.tensor([6,6]))
            self.assertTrue(torch.isfinite(loss)); loss.backward()


if __name__=='__main__': unittest.main()
