# -*- coding: UTF-8 -*-
"""
SocialReader: extends BaseReader to also load the user-user trust edges.
Builds a symmetric, normalized social adjacency matrix stored on the corpus,
which social recommenders (EGCL / social baselines) use for social propagation.
"""
import os
import logging
import numpy as np
import pandas as pd
import scipy.sparse as sp

from helpers.BaseReader import BaseReader


class SocialReader(BaseReader):
    def __init__(self, args):
        super().__init__(args)
        self._read_trust()

    def _read_trust(self):
        trust_path = os.path.join(self.prefix, self.dataset, "trust.csv")
        if not os.path.exists(trust_path):
            logging.warning("No trust.csv found for dataset %s; social adjacency is empty." % self.dataset)
            self.social_neighbors = [[] for _ in range(self.n_users)]
            self.social_adj = sp.csr_matrix((self.n_users, self.n_users), dtype=np.float32)
            self.social_norm_adj = sp.csr_matrix((self.n_users, self.n_users), dtype=np.float32)
            return

        edges = pd.read_csv(trust_path, sep=self.sep)
        rows, cols = edges["user_id"].values, edges["friend_id"].values

        A = sp.dok_matrix((self.n_users, self.n_users), dtype=np.float32)
        for u, v in zip(rows, cols):
            if 0 <= u < self.n_users and 0 <= v < self.n_users:
                A[u, v] = 1.0
                A[v, u] = 1.0  # symmetric trust
        A = A.tocsr()

        # binary social adjacency (for social regularization)
        self.social_adj = A

        # neighbor lists (for neighbor pooling / sampling)
        self.social_neighbors = [[] for _ in range(self.n_users)]
        coo = A.tocoo()
        for u, v in zip(coo.row, coo.col):
            self.social_neighbors[u].append(int(v))

        # D^-1/2 A D^-1/2 normalization
        rowsum = np.array(A.sum(1)).flatten() + 1e-10
        d_inv_sqrt = np.power(rowsum, -0.5)
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
        d_mat = sp.diags(d_inv_sqrt)
        self.social_norm_adj = (d_mat.dot(A).dot(d_mat)).tocsr()
