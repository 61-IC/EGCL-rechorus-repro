# -*- coding: UTF-8 -*-
"""
EGCL (Wu et al., TOIS 2026) — PyTorch re-implementation on ReChorus.
Paper: EGCL: An Effective and Efficient Graph Contrastive Learning Framework for Social Recommendation.

Three modules are ported in a CPU-friendly, faithful-but-simplified form:
  1. Graph Adaptive Propagation (GAP): heat-kernel node/layer adaptive aggregation
     (rho = sigmoid(log(deg+eps)), phi^(l) = rho^l e^{-rho}/l!, detached) plus a
     learnable layer-weight readout.
  2. Augmentation-free dual contrastive learning:
       - Intra-CL: user<->neighbor-item pooling; social user<->social neighbor pooling.
       - Inter-CL: interest-domain user embedding aligned with social-domain user embedding.
     InfoNCE over L2-normalized embeddings with temperature tau.
  3. Adaptive-weight supervised loss: an MLP produces a per positive-pair weight delta
     (softplus + floor) that up-weights informative positives inside the BPR ranking loss.

Deviations from the official TF implementation (documented in the report):
  * The item-side Intra-CL (M x M) is dropped to keep CPU memory bounded; user-side and
    social-side Intra-CL are retained.
  * The bi-level optimization (separate weight-generator / model-parameter optimizers) is
    simplified to a single optimizer over all parameters, matching the framework's
    BaseRunner single-optimizer contract.
  * The social-domain weighted square loss is folded into the social Intra-CL consistency term.
Reader: SocialReader. Runner: BaseRunner.
"""
import math
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import GeneralModel


def sp_to_tensor(X: sp.csr_matrix) -> torch.sparse.Tensor:
    coo = X.tocoo()
    idx = np.vstack([coo.row, coo.col])
    val = torch.from_numpy(coo.data).float()
    return torch.sparse_coo_tensor(torch.from_numpy(idx), val, coo.shape)


def _info_nce(z1: torch.Tensor, z2: torch.Tensor, tau: float, n_neg: int = 256) -> torch.Tensor:
    """Aligned InfoNCE: diagonal entries are positives; a sampled negative pool bounds cost."""
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    N = z1.size(0)
    pos_sim = (z1 * z2).sum(dim=-1) / tau  # diagonal positives
    if n_neg and n_neg < N:
        neg_idx = torch.randint(0, N, (N, n_neg), device=z1.device)
        neg_pool = z2[neg_idx]  # [N, n_neg, E]
        neg_sim = torch.einsum('ne,nbe->nb', z1, neg_pool) / tau
        logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
    else:
        logits = z1 @ z2.t() / tau
    labels = torch.arange(N, device=z1.device) if logits.size(1) == N else torch.zeros(N, dtype=torch.long, device=z1.device)
    return F.cross_entropy(logits, labels)


class EGCL(GeneralModel):
    reader = 'SocialReader'
    runner = 'BaseRunner'
    extra_log_args = ['emb_size', 'n_layers', 'tau', 'lambda_intra', 'lambda_inter']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64, help='Embedding size.')
        parser.add_argument('--n_layers', type=int, default=3, help='GCN propagation layers.')
        parser.add_argument('--tau', type=float, default=0.05, help='Contrastive temperature.')
        parser.add_argument('--lambda_intra', type=float, default=1e-6, help='Intra-CL coefficient.')
        parser.add_argument('--lambda_inter', type=float, default=1e-8, help='Inter-CL coefficient.')
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        GeneralModel.__init__(self, args, corpus)
        self.emb_size = args.emb_size
        self.n_layers = args.n_layers
        self.tau = args.tau
        self.lambda_intra = args.lambda_intra
        self.lambda_inter = args.lambda_inter

        # ---- embeddings ----
        self.u_emb = nn.Embedding(self.user_num, self.emb_size)
        self.i_emb = nn.Embedding(self.item_num, self.emb_size)
        self.u_soc_emb = nn.Embedding(self.user_num, self.emb_size)
        nn.init.normal_(self.u_emb.weight, std=0.01)
        nn.init.normal_(self.i_emb.weight, std=0.01)
        nn.init.normal_(self.u_soc_emb.weight, std=0.01)

        # adaptive positive-pair weight MLP: [u, i, u*i] -> weight
        self.delta_mlp = nn.Linear(self.emb_size * 3, 1)
        # learnable layer-weight readout
        self.layer_w = nn.Parameter(torch.zeros(self.n_layers + 1))

        # ---- interaction adjacency R (u x i) ----
        R = sp.dok_matrix((self.user_num, self.item_num), dtype=np.float32)
        for u, items in corpus.train_clicked_set.items():
            for i in items:
                R[u, i] = 1.0
        R = R.tocsr()
        u_deg = np.array(R.sum(1)).flatten()
        i_deg = np.array(R.sum(0)).flatten()
        u_deg[u_deg == 0] = 1.0
        i_deg[i_deg == 0] = 1.0

        D_u_inv = sp.diags(1.0 / u_deg)
        self.R_row_norm = sp_to_tensor(D_u_inv.dot(R)).to(self.device)  # u <- neighbor items (u x i)
        self.R_col_norm = sp_to_tensor((R.T.dot(D_u_inv))).to(self.device)  # i <- neighbor users (i x u)
        self.register_buffer('social_norm_adj', sp_to_tensor(corpus.social_norm_adj).to(self.device))

        # heat-kernel centrality rho (detached, no gradient through degrees)
        rho_u = torch.sigmoid(torch.log(torch.from_numpy(u_deg).float() + 1e-7))
        rho_i = torch.sigmoid(torch.log(torch.from_numpy(i_deg).float() + 1e-7))
        self.register_buffer('rho_u', rho_u.detach())
        self.register_buffer('rho_i', rho_i.detach())

        # cached full embeddings / contrastive pools filled by _encode
        self._eu = self._ei = self._m_soc = None
        self._c_u = self._c_u_soc = None

    def _heat_kernel(self, rho: torch.Tensor, layer: int) -> torch.Tensor:
        # phi^(l) = rho^l * e^{-rho} / l!
        return torch.pow(rho, layer) * torch.exp(-rho) / math.factorial(layer)

    def _encode(self):
        # ---- interest domain: alternating user/item propagation ----
        u_layers = [self.u_emb.weight]
        i_layers = [self.i_emb.weight]
        u_prev, i_prev = self.u_emb.weight, self.i_emb.weight
        for l in range(1, self.n_layers + 1):
            phi_u = self._heat_kernel(self.rho_u, l).unsqueeze(1)
            phi_i = self._heat_kernel(self.rho_i, l).unsqueeze(1)
            u_next = phi_u * torch.sparse.mm(self.R_row_norm, i_prev)
            i_next = phi_i * torch.sparse.mm(self.R_col_norm, u_prev)
            u_layers.append(u_next)
            i_layers.append(i_next)
            u_prev, i_prev = u_next, i_next

        # learnable layer-weight readout (softmax over layers)
        w = F.softmax(self.layer_w, dim=0)
        eu = sum(w[l] * u_layers[l] for l in range(self.n_layers + 1))
        ei = sum(w[l] * i_layers[l] for l in range(self.n_layers + 1))

        # ---- social domain propagation ----
        soc_layers = [self.u_soc_emb.weight]
        m_prev = self.u_soc_emb.weight
        for l in range(1, self.n_layers + 1):
            phi_u = self._heat_kernel(self.rho_u, l).unsqueeze(1)
            m_prev = phi_u * torch.sparse.mm(self.social_norm_adj, m_prev)
            soc_layers.append(m_prev)
        m_soc = sum(w[l] * soc_layers[l] for l in range(self.n_layers + 1))

        # neighbor-pooled embeddings for contrastive learning
        c_u = torch.sparse.mm(self.R_row_norm, ei)              # neighbor-item pooling
        c_u_soc = torch.sparse.mm(self.social_norm_adj, m_soc)  # social neighbor pooling

        self._eu, self._ei, self._m_soc = eu, ei, m_soc
        self._c_u, self._c_u_soc = c_u, c_u_soc
        return eu, ei, m_soc

    def _delta(self, u_e: torch.Tensor, i_e: torch.Tensor) -> torch.Tensor:
        z = torch.cat([u_e, i_e, u_e * i_e], dim=-1)
        # adaptive weight bounded in [1, 3] to avoid late-stage weight inflation
        return 1.0 + 2.0 * torch.sigmoid(self.delta_mlp(z))

    def forward(self, feed_dict):
        self._encode()
        eu, ei = self._eu, self._ei
        u = feed_dict['user_id']
        i = feed_dict['item_id']
        u_e, i_e = eu[u], ei[i]
        prediction = (u_e[:, None, :] * i_e).sum(dim=-1)
        return {'prediction': prediction.view(feed_dict['batch_size'], -1),
                'user_id': u, 'item_id': i}

    def loss(self, out_dict):
        if self._eu is None:
            self._encode()
        eu, ei, m_soc = self._eu, self._ei, self._m_soc
        c_u, c_u_soc = self._c_u, self._c_u_soc
        u = out_dict['user_id']
        iids = out_dict['item_id']
        u_e, i_e = eu[u], ei[iids]

        # prediction scores with adaptive positive weight
        score = (u_e[:, None, :] * i_e).sum(dim=-1)
        pos_score, neg_score = score[:, 0], score[:, 1:]
        delta_pos = self._delta(u_e, i_e[:, 0]).squeeze(-1)

        neg_softmax = (neg_score - neg_score.max()).softmax(dim=1)
        bpr = -(((delta_pos[:, None] * pos_score[:, None] - neg_score).sigmoid()
                 * neg_softmax).sum(dim=1)).clamp(min=1e-8, max=1 - 1e-8).log().mean()

        # ---- augmentation-free dual contrastive loss ----
        intra_u = _info_nce(eu, c_u, self.tau)
        intra_soc = _info_nce(m_soc, c_u_soc, self.tau)
        inter = _info_nce(eu, m_soc, self.tau)

        loss = bpr + self.lambda_intra * (intra_u + intra_soc) / 2.0 + self.lambda_inter * inter
        return loss
