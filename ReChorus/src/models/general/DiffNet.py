# -*- coding: UTF-8 -*-
"""
DiffNet (Li et al., AAAI 2016) — simplified social-propagation baseline on ReChorus.
User representation fuses interest embedding with a social-domain embedding that is
propagated layer by layer over the trust graph:
    h^0 = E_soc ;  h^{k+1} = D^{-1/2} A D^{-1/2} h^k
    u = E_int + alpha * mean_k h^k
Reader: SocialReader; Loss: BPR.
"""
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn

from models.BaseModel import GeneralModel


def sp_to_tensor(X: sp.csr_matrix) -> torch.sparse.Tensor:
    coo = X.tocoo()
    idx = np.vstack([coo.row, coo.col])
    val = torch.from_numpy(coo.data).float()
    return torch.sparse_coo_tensor(torch.from_numpy(idx), val, coo.shape)


class DiffNet(GeneralModel):
    reader = 'SocialReader'
    runner = 'BaseRunner'
    extra_log_args = ['emb_size', 'n_layers', 'social_alpha']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64, help='Embedding size.')
        parser.add_argument('--n_layers', type=int, default=2, help='Social propagation layers.')
        parser.add_argument('--social_alpha', type=float, default=0.5, help='Fusion weight on social embedding.')
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        GeneralModel.__init__(self, args, corpus)
        self.emb_size = args.emb_size
        self.n_layers = args.n_layers
        self.social_alpha = args.social_alpha

        self.u_int = nn.Embedding(self.user_num, self.emb_size)
        self.i_emb = nn.Embedding(self.item_num, self.emb_size)
        self.u_soc = nn.Embedding(self.user_num, self.emb_size)
        nn.init.normal_(self.u_int.weight, std=0.01)
        nn.init.normal_(self.i_emb.weight, std=0.01)
        nn.init.normal_(self.u_soc.weight, std=0.01)

        self.register_buffer('social_norm_adj', sp_to_tensor(corpus.social_norm_adj).to(self.device))

    def _social_all(self):
        h = self.u_soc.weight
        layers = [h]
        for _ in range(self.n_layers):
            h = torch.sparse.mm(self.social_norm_adj, h)
            layers.append(h)
        soc_all = torch.stack(layers, dim=1).mean(dim=1)
        return self.u_int.weight + self.social_alpha * soc_all

    def forward(self, feed_dict):
        u_all = self._social_all()
        u = u_all[feed_dict['user_id']]
        i = self.i_emb(feed_dict['item_id'])
        prediction = (u[:, None, :] * i).sum(dim=-1)
        return {'prediction': prediction.view(feed_dict['batch_size'], -1)}

    def loss(self, out_dict):
        return super().loss(out_dict)
