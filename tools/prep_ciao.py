# -*- coding: utf-8 -*-
"""
Convert EGCL's Ciao dataset (rating + trust edges) into ReChorus format.
Outputs: data/Ciao/{train.csv, dev.csv, test.csv, trust.csv}
  train.csv: user_id \t item_id \t time
  dev/test.csv: user_id \t item_id \t time \t neg_items (python list string)
  trust.csv: user_id \t friend_id (social trust edges, 1-based ids)
"""
import os
import csv
import random
from collections import defaultdict

EGCL = r"C:\Users\Sylvia-L\Doubao\chats\2026-12-22\new-chat\EGCL_repo\EGCL-main\dataset"
TMP = os.path.join(EGCL, "_tmp_ciao")
OUT = r"C:\Users\Sylvia-L\Doubao\chats\2026-12-22\new-chat\ReChorus\ReChorus-master\data\Ciao"
NEG = 100
SEED = 0
random.seed(SEED)

# raw id -> inner id (from EGCL mapping files)
raw2u, raw2i = {}, {}
with open(os.path.join(TMP, "ciao_ratio_u0_i0.user2id"), encoding="utf-8") as f:
    for line in f:
        raw, inner = line.strip().split(",")
        raw2u[int(raw)] = int(inner)
with open(os.path.join(TMP, "ciao_ratio_u0_i0.item2id"), encoding="utf-8") as f:
    for line in f:
        raw, inner = line.strip().split(",")
        raw2i[int(raw)] = int(inner)

N_USERS, N_ITEMS = 7267, 11211


def read_ij(fn):
    rows = []
    with open(os.path.join(TMP, fn), encoding="utf-8") as f:
        for line in f:
            u, i, _ = line.strip().split(",")
            rows.append((int(u), int(i)))
    return rows


train = read_ij("ciao_ratio_u0_i0.train")
test = read_ij("ciao_ratio_u0_i0.test")

# all clicked items per inner user (train + test), for negative sampling
clicked = defaultdict(set)
for u, i in train + test:
    clicked[u].add(i)

# split dev from train: last interaction of each user
by_u = defaultdict(list)
for u, i in train:
    by_u[u].append(i)
dev, new_train = [], []
for u, items in by_u.items():
    if len(items) >= 2:
        dev.append((u, items[-1]))
        new_train.extend((u, x) for x in items[:-1])
    else:
        new_train.extend((u, x) for x in items)

all_items = set(range(N_ITEMS))


def neg_sample(u):
    avail = list(all_items - clicked[u])
    random.shuffle(avail)
    return avail[:NEG]


os.makedirs(OUT, exist_ok=True)

with open(os.path.join(OUT, "train.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["user_id", "item_id", "time"])
    for t, (u, i) in enumerate(new_train):
        w.writerow([u + 1, i + 1, t])


def write_eval(fn, rows):
    with open(os.path.join(OUT, fn), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["user_id", "item_id", "time", "neg_items"])
        for t, (u, i) in enumerate(rows):
            w.writerow([u + 1, i + 1, t, str(neg_sample(u))])


write_eval("dev.csv", dev)
write_eval("test.csv", test)

# trust edges: raw -> inner -> 1-based
trust = []
with open(os.path.join(EGCL, "ciao.uu"), encoding="utf-8") as f:
    for line in f:
        a, b = line.strip().split(",")
        a, b = int(a), int(b)
        if a in raw2u and b in raw2u:
            trust.append((raw2u[a] + 1, raw2u[b] + 1))

with open(os.path.join(OUT, "trust.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["user_id", "friend_id"])
    for a, b in trust:
        w.writerow([a, b])

print("users=%d items=%d train=%d dev=%d test=%d trust=%d" % (
    N_USERS, N_ITEMS, len(new_train), len(dev), len(test), len(trust)))
