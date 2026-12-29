# -*- coding: UTF-8 -*-
"""
SocialMF (Jamali & Ester, RecSys 2010): matrix factorization regularized by trust edges.
Social baseline implemented on ReChorus.
    L = BPR(u, i) + lambda_social * sum_{(u,v) in E} ||e_u - e_v||^2
Reader: SocialReader (loads trust.csv, builds symmetric / normalized social adjacency).
"""
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn

from models.BaseModel import GeneralModel


def sparse_to_sp_tensor(X: sp.csr_matrix) -> torch.sparse.Tensor:
    coo = X.tocoo()
    idx = torch.LongTensor([coo.row, coo.col])
    val = torch.from_numpy(coo.data).float()
    return torch.sparse.FloatTensor(idx, val, coo.shape)


class SocialMF(GeneralModel):
    reader = 'SocialReader'
    runner = 'BaseRunner'
    extra_log_args = ['emb_size', 'lambda_social']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64, help='Embedding size.')
        parser.add_argument('--lambda_social', type=float, default=1.0, help='Social regularization weight.')
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        GeneralModel.__init__(self, args, corpus)
        self.emb_size = args.emb_size
        self.lambda_social = args.lambda_social

        self.u_emb = nn.Embedding(self.user_num, self.emb_size)
        self.i_emb = nn.Embedding(self.item_num, self.emb_size)
        nn.init.normal_(self.u_emb.weight, std=0.01)
        nn.init.normal_(self.i_emb.weight, std=0.01)

        # symmetric trust adjacency (for Laplacian regularization)
        social_adj = corpus.social_adj
        self.register_buffer('social_adj', sparse_to_sp_tensor(social_adj).to(self.device))
        deg = np.array(social_adj.sum(1)).flatten()
        self.register_buffer('social_deg', torch.from_numpy(deg).float().to(self.device))

    def forward(self, feed_dict):
        u = self.u_emb(feed_dict['user_id'])          # [B, emb]
        i = self.i_emb(feed_dict['item_id'])          # [B, C, emb]
        prediction = (u[:, None, :] * i).sum(dim=-1)
        return {'prediction': prediction.view(feed_dict['batch_size'], -1)}

    def loss(self, out_dict):
        bpr = super().loss(out_dict)
        U = self.u_emb.weight
        AU = torch.sparse.mm(self.social_adj, U)
        # sum_{(u,v)} ||e_u - e_v||^2  (symmetric adjacency, no factor 2 in front)
        lap = (self.social_deg * U.pow(2).sum(dim=1)).sum() - 2.0 * (U * AU).sum()
        lap = lap / self.user_num
        return bpr + self.lambda_social * lap
