"""ReChorus integration of the official GFormer architecture and training objective.

The model follows the author's released code, not a claim of numerical equivalence
to the original paper experiments. All deliberate changes are in IMPLEMENTATION.md.
"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
import torch
import torch.nn.functional as F

from models.BaseModel import GeneralModel


class GFormer(GeneralModel):
    reader = 'BaseReader'
    runner = 'CourseRunner'
    extra_log_args = ['emb_size', 'n_layers', 'ablation']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=16)
        parser.add_argument('--n_layers', type=int, default=2)
        parser.add_argument('--anchor_count', type=int, default=8)
        parser.add_argument('--ssl_nodes', type=int, default=256)
        parser.add_argument('--gformer_reg', type=float, default=1e-4)
        parser.add_argument('--ssl_weight', type=float, default=1.0)
        parser.add_argument('--independence_weight', type=float, default=.001)
        parser.add_argument('--ablation', choices=['full','random_mask','no_position'], default='full')
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        if args.emb_size % 4:
            raise ValueError('embedding size must be divisible by 4 heads')
        self.ablation = args.ablation
        self.ssl_nodes = args.ssl_nodes
        self.reg = args.gformer_reg
        self.ssl_weight = args.ssl_weight
        self.independence_weight = args.independence_weight
        # Each instance has its own upstream args module; no cross-model global state.
        spec = importlib.util.spec_from_file_location('isolated_gformer_core',
                              Path(__file__).with_name('gformer_core.py'))
        core = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(core)
        cfg = SimpleNamespace(user=self.user_num, item=self.item_num, latdim=args.emb_size,
            head=4, gcn_layer=args.n_layers, pnn_layer=0 if self.ablation=='no_position' else 1,
            gtw=.1, anchor_set_num=args.anchor_count, device=self.device,
            addRate=.01, sub=.1, keepRate=.9, ext=.5, reRate=.8)
        core.args = cfg
        self.network = core.Model(core.GTLayer())
        self.masker = core.RandomMaskSubgraphs(self.user_num, self.item_num)
        # Keep sampler registered so its fixed PNN projection is saved with checkpoint.
        self.sampler = core.LocalGraph(self.network.gtLayers)
        self.anchor_count = args.anchor_count
        self.n_nodes = self.user_num+self.item_num
        train = corpus.data_df['train']
        u = train.user_id.to_numpy(dtype=np.int64)
        i = train.item_id.to_numpy(dtype=np.int64)+self.user_num
        row=np.concatenate([u,i]); col=np.concatenate([i,u])
        matrix=sp.coo_matrix((np.ones(len(row)),(row,col)),shape=(self.n_nodes,self.n_nodes)).tocsr()
        matrix.data[:]=1
        self._train_csr=matrix
        # Padding nodes are isolated, including from self-loop augmentation.
        active=np.setdiff1d(np.arange(self.n_nodes),[0,self.user_num])
        matrix=matrix+sp.csr_matrix((np.ones(len(active)),(active,active)),shape=matrix.shape)
        self.register_buffer('full_adj',self._to_tensor(matrix,normalize=True))
        self.register_buffer('anchor_ids',torch.zeros(args.anchor_count,dtype=torch.long))
        self.register_buffer('anchor_weights',torch.zeros(args.anchor_count,self.n_nodes))
        self.active_nodes=active
        self._cached=None
        self.last_components={}

    def _to_tensor(self, matrix, normalize=False):
        if normalize:
            degree=np.asarray(matrix.sum(1)).ravel()
            inv=np.zeros_like(degree,dtype=np.float64)
            np.divide(1,np.sqrt(degree),out=inv,where=degree>0)
            matrix=sp.diags(inv)@matrix@sp.diags(inv)
        coo=matrix.tocoo()
        return torch.sparse_coo_tensor(torch.from_numpy(np.stack([coo.row,coo.col])).long(),
            torch.from_numpy(coo.data.astype(np.float32)),coo.shape).coalesce().to(self.device)

    def refresh_anchors(self):
        ids=np.random.choice(self.active_nodes,self.anchor_count,replace=False)
        distances=shortest_path(self._train_csr, directed=False, indices=ids, unweighted=True)
        weights=np.divide(1,distances+1,out=np.zeros_like(distances),where=np.isfinite(distances))
        self.anchor_ids.copy_(torch.from_numpy(ids).to(self.device))
        self.anchor_weights.copy_(torch.from_numpy(weights.astype(np.float32)).to(self.device))

    def _handler(self):
        return SimpleNamespace(anchorset_id=self.anchor_ids,dists_tensor=self.anchor_weights)

    def clear_cache(self):
        self._cached=None

    def encode(self):
        if not self.training and self._cached is not None:
            return self._cached
        u,i,_,_=self.network(self._handler(),True,self.full_adj,self.full_adj,self.full_adj)
        if not self.training:
            self._cached=(u,i)
        return u,i

    def forward(self, feed_dict):
        u,i=self.encode()
        return {'prediction':(u[feed_dict['user_id']][:,None,:]*i[feed_dict['item_id']]).sum(-1)}

    def _contrast(self, ids, left, right=None):
        # Uniform anchors; all real candidate nodes remain in the denominator.
        if right is None:
            ids=torch.unique(ids)
            right=left
        if len(ids)>self.ssl_nodes:
            ids=ids[torch.randperm(len(ids),device=ids.device)[:self.ssl_nodes]]
        return torch.logsumexp(left[ids]@right[1:].T,dim=-1).mean()

    def training_loss(self, users, positives, negatives):
        self.clear_cache()
        handler=self._handler()
        with torch.no_grad():
            if self.ablation=='no_position':
                # Remove topology in both discovery and training branches.
                original=self.sampler.pnn
                self.sampler.pnn=PositionIdentity()
                attention,aug=self.sampler(self.full_adj,self.network.getEgoEmbeds(),handler)
                self.sampler.pnn=original
            else:
                attention,aug=self.sampler(self.full_adj,self.network.getEgoEmbeds(),handler)
            if self.ablation=='random_mask':
                attention=torch.ones_like(attention)
            enc,dec,rationale,complement=self.masker(aug,attention)
            # Upstream augmentation may sample padding self loops; remove padding.
            enc,dec,rationale,complement=[self._remove_padding(a) for a in (enc,dec,rationale,complement)]
        u,i,c,s=self.network(handler,False,rationale,complement,enc,dec)
        rec=-(u[users]*i[positives]).sum(-1).mean()
        subu=s[users]; subi=s[self.user_num+positives]
        aux=F.softplus(-((subu*subi).sum(-1)-(subu*i[negatives]).sum(-1))).mean()
        ssl=self._contrast(users,u)+self._contrast(positives,i)
        cross=self._contrast(users,u,i)
        # Exact elementwise logsumexp form used by upstream contrastNCE (not InfoNCE).
        selected=users
        if len(selected)>self.ssl_nodes:
            selected=selected[torch.randperm(len(selected),device=users.device)[:self.ssl_nodes]]
        independence=torch.logsumexp(s[selected]*c[selected],dim=-1).mean()
        reg=sum(p.square().sum() for p in self.network.parameters())*self.reg
        loss=rec+aux+self.ssl_weight*ssl+cross+self.independence_weight*independence+reg
        self.last_components={k:float(v.detach()) for k,v in
            dict(rec=rec,aux=aux,ssl=ssl,cross=cross,independence=independence,reg=reg).items()}
        return loss

    def _remove_padding(self, a):
        a=a.coalesce(); idx=a.indices()
        keep=(idx[0]!=0)&(idx[1]!=0)&(idx[0]!=self.user_num)&(idx[1]!=self.user_num)
        return torch.sparse_coo_tensor(idx[:,keep],a.values()[keep],a.shape,device=a.device).coalesce()


class PositionIdentity(torch.nn.Module):
    def forward(self,handler,embeds):
        return embeds
