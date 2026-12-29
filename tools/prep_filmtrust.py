# -*- coding: utf-8 -*-
"""
Convert FilmTrust (ratings.txt + trust.txt) into ReChorus format.
Outputs: data/FilmTrust/{train.csv, dev.csv, test.csv, trust.csv}
  train.csv: user_id \t item_id \t time
  dev/test.csv: user_id \t item_id \t time \t neg_items (python list string)
  trust.csv: user_id \t friend_id (1-based ids)
"""
import os
import csv
import random
from collections import defaultdict

RAW = r"C:\Users\Sylvia-L\Doubao\chats\2026-12-22\new-chat\ReChorus\ReChorus-master\data\FilmTrust\raw"
OUT = r"C:\Users\Sylvia-L\Doubao\chats\2026-12-22\new-chat\ReChorus\ReChorus-master\data\FilmTrust"
NEG = 100
SEED = 0
random.seed(SEED)

# ---- read raw ratings ----
ratings = []
u_set, i_set = set(), set()
with open(os.path.join(RAW, "ratings.txt"), encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        u, i, _r = line.split()
        u, i = int(u), int(i)
        ratings.append((u, i))
        u_set.add(u)
        i_set.add(i)

u_map = {u: k + 1 for k, u in enumerate(sorted(u_set))}
i_map = {i: k + 1 for k, i in enumerate(sorted(i_set))}
N_USERS, N_ITEMS = len(u_map), len(i_map)

by_u = defaultdict(list)
for u, i in ratings:
    by_u[u_map[u]].append(i_map[i])

clicked = defaultdict(set)
for u, items in by_u.items():
    clicked[u].update(items)

train, dev, test = [], [], []
for u, items in by_u.items():
    items = items[:]
    n = len(items)
    if n >= 3:
        test.append((u, items[-1]))
        dev.append((u, items[-2]))
        train.extend((u, x) for x in items[:-2])
    elif n == 2:
        dev.append((u, items[-1]))
        train.extend((u, x) for x in items[:-1])
    else:
        train.extend((u, x) for x in items)

all_items = set(range(1, N_ITEMS + 1))


def neg_sample(u):
    avail = list(all_items - clicked[u])
    random.shuffle(avail)
    return avail[:NEG]


os.makedirs(OUT, exist_ok=True)

with open(os.path.join(OUT, "train.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["user_id", "item_id", "time"])
    for t, (u, i) in enumerate(train):
        w.writerow([u, i, t])


def write_eval(fn, rows):
    with open(os.path.join(OUT, fn), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["user_id", "item_id", "time", "neg_items"])
        for t, (u, i) in enumerate(rows):
            w.writerow([u, i, t, str(neg_sample(u))])


write_eval("dev.csv", dev)
write_eval("test.csv", test)

# ---- trust edges ----
trust = []
with open(os.path.join(RAW, "trust.txt"), encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        a, b, _v = line.split()
        a, b = int(a), int(b)
        if a in u_map and b in u_map:
            trust.append((u_map[a], u_map[b]))

with open(os.path.join(OUT, "trust.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["user_id", "friend_id"])
    for a, b in trust:
        w.writerow([a, b])

print("users=%d items=%d train=%d dev=%d test=%d trust=%d" % (
    N_USERS, N_ITEMS, len(train), len(dev), len(test), len(trust)))
