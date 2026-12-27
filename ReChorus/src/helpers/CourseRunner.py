"""Full-batch runner for a common CPU optimizer budget on the full training data.

All positive training interactions contribute once to each optimizer update.
Evaluation and checkpoint selection continue to use ReChorus BaseRunner.
"""
import logging
import numpy as np
import torch
import scipy.sparse as sp
from helpers.BaseRunner import BaseRunner


class CourseRunner(BaseRunner):
    def __init__(self,args):
        super().__init__(args)
        self.seed=getattr(args,'random_seed',0)

    def fit(self,dataset,epoch=-1):
        model=dataset.model
        model.train()
        if hasattr(model,'clear_cache'):
            model.clear_cache()
        if model.optimizer is None:
            model.optimizer=self._build_optimizer(model)
        users=np.asarray(dataset.data['user_id'],dtype=np.int64)
        pos=np.asarray(dataset.data['item_id'],dtype=np.int64)
        if not hasattr(self,'_negative_csr'):
            self._negative_csr=sp.csr_matrix((np.ones(len(users)),(users,pos)),
                                            shape=(model.user_num,model.item_num))
            if np.max(self._negative_csr.getnnz(1))>=model.item_num-1:
                raise ValueError('A user has no unobserved training-negative candidate')
        # Independent stream: same training negatives across models for a seed/epoch.
        rng=np.random.RandomState(2027+epoch+self.seed*997)
        neg=rng.randint(1,model.item_num,size=len(users))
        bad=np.asarray(self._negative_csr[users,neg]).ravel()>0
        while bad.any():
            neg[bad]=rng.randint(1,model.item_num,size=int(bad.sum()))
            bad=np.asarray(self._negative_csr[users,neg]).ravel()>0
        u=torch.as_tensor(users,device=model.device)
        p=torch.as_tensor(pos,device=model.device)
        n=torch.as_tensor(neg,device=model.device)
        model.optimizer.zero_grad(set_to_none=True)
        if hasattr(model,'training_loss'):
            model.refresh_anchors()
            loss=model.training_loss(u,p,n)
        else:
            # BUIR uses positives only and retains its EMA target update.
            is_buir=hasattr(model,'_update_target')
            items=p[:,None] if is_buir else torch.stack([p,n],dim=1)
            out=model({'user_id':u,'item_id':items,'phase':'train','batch_size':len(u)})
            loss=model.loss(out)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite training loss at epoch {epoch}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),20.)
        model.optimizer.step()
        if hasattr(model,'_update_target'):
            model._update_target()
        if hasattr(model,'clear_cache'):
            model.clear_cache()
        return float(loss.detach())

    @torch.no_grad()
    def predict(self,dataset,save_prediction=False):
        model=dataset.model
        model.eval()
        # LightGCN graph propagation once per evaluation, not once per batch.
        if hasattr(model,'encoder') and model.__class__.__name__=='LightGCN':
            all_u=torch.arange(model.user_num,device=model.device)
            all_i=torch.arange(model.item_num,device=model.device)
            ue,ie=model.encoder(all_u,all_i)
            users=np.asarray(dataset.data['user_id'])
            predictions=[]
            for start in range(0,len(users),self.eval_batch_size):
                end=min(start+self.eval_batch_size,len(users))
                items=np.asarray([[dataset.data['item_id'][j]]+dataset.data['neg_items'][j]
                                 for j in range(start,end)])
                u=torch.as_tensor(users[start:end],device=model.device)
                i=torch.as_tensor(items,device=model.device)
                predictions.append((ue[u,None,:]*ie[i]).sum(-1).cpu().numpy())
            return np.concatenate(predictions)
        return super().predict(dataset,save_prediction)
