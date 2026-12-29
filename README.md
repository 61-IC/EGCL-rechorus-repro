# EGCL 在 ReChorus 框架上的复现与对比

理论课期末大作业。选题论文：**EGCL: An Effective and Efficient Graph Contrastive Learning
Framework for Social Recommendation**。

本仓库基于 [ReChorus](https://github.com/THUDM/ReChorus) 推荐系统框架，以 PyTorch 复现 EGCL，
并实现两个社交推荐基线（SocialMF、DiffNet），在 **Ciao** 与 **FilmTrust** 两个含信任边的社交数据集上对比。

## 1. 目录结构（自包含）

```
code_submission/
├── README.md                  # 本文件
├── results_summary.md         # 本机实测指标与复现观察（真实跑出，未照搬论文）
└── ReChorus/                  # 可直接运行的框架副本
    ├── src/
    │   ├── helpers/SocialReader.py          # 社交 Reader：加载信任边、构建对称/归一化邻接
    │   └── models/general/
    │       ├── SocialMF.py                   # 基线 1：BPR + 拉普拉斯社交正则
    │       ├── DiffNet.py                    # 基线 2：社交邻居嵌入逐层扩散 + 兴趣融合
    │       └── EGCL.py                       # 复现目标：GAP + 双域对比 + 自适应加权
    ├── tools/
    │   ├── prep_ciao.py                     # Ciao 原始数据 → ReChorus 格式
    │   └── prep_filmtrust.py                 # FilmTrust 原始数据 → ReChorus 格式
    └── data/
        ├── Ciao/{train,dev,test,trust}.csv
        └── FilmTrust/{train,dev,test,trust}.csv
```

框架核心（Reader/Runner/模型注册/评估流程）沿用 ReChorus 原版，仅在 `general` 类别下新增社交
Reader 与社交模型；新文件由 `helpers/__init__.py`、`models/general/__init__.py` 的 glob 自动注册，
无需改动框架注册逻辑。

## 2. 环境依赖

- Python 3.11（开发实测 3.11.4，纯 CPU 环境）
- torch 2.x（CPU 版即可）、numpy、pandas、scipy、scikit-learn、tqdm、PyYAML

```bash
pip install torch numpy pandas scipy scikit-learn tqdm pyyaml
```

## 3. 数据格式

- `train.csv`：`user_id \t item_id \t time`
- `dev.csv` / `test.csv`：`user_id \t item_id \t time \t neg_items`（`neg_items` 为 Python list 字符串）
- `trust.csv`：`user_id \t friend_id`（1-based ID，对称化由 Reader 完成）

预处理脚本从原始评分/信任文件重映射 ID、按用户划分 train/dev/test、为 dev/test 各采 100 个未交互负样本。

## 4. 运行命令

在 `ReChorus/src/` 目录下执行（CPU 环境建议 `--num_workers 0`，避免 Windows 多进程问题）：

```bash
# SocialMF 基线（Ciao）
python main.py --model_name SocialMF --emb_size 32 --lambda_social 1.0 --lr 1e-3 \
    --dataset Ciao --path ../data/ --epoch 6 --num_workers 0

# DiffNet 基线（Ciao）
python main.py --model_name DiffNet --emb_size 32 --n_layers 2 --social_alpha 0.5 --lr 1e-3 \
    --dataset Ciao --path ../data/ --epoch 6 --num_workers 0

# EGCL 复现（Ciao；对比系数默认 λ_intra=1e-6、λ_inter=1e-8，δ∈[1,3]）
python main.py --model_name EGCL --emb_size 32 --n_layers 2 --tau 0.05 --lr 1e-3 \
    --dataset Ciao --path ../data/ --epoch 6 --num_workers 0

# FilmTrust：把 --dataset Ciao 换成 --dataset FilmTrust 即可，其余参数不变
```

首次运行 Reader 会按 `data/<dataset>/<Reader>.pkl` 缓存；数据有改动时加 `--regenerate 1` 重建。

## 5. EGCL 模型与论文模块对照

| 论文模块 | 本仓库实现位置 |
|---|---|
| GAP 图自适应传播（热核节点/层自适应聚合 + 层权重 readout） | `EGCL._encode`、`EGCL._heat_kernel` |
| 无增强双域对比（Intra：用户↔邻居物品、社交用户↔社交邻居；Inter：兴趣域↔社交域用户） | `EGCL.loss`、`_info_nce` |
| 自适应加权监督损失（正样本对重要性权重 δ） | `EGCL._delta`、`EGCL.loss` |
| 社交信任边加载与归一化邻接 | `SocialReader` |

## 6. 本机实测结果

详见 [`results_summary.md`](./results_summary.md)。摘要（CPU，emb_size=32，Best Iter，HR@10 / NDCG@10）：

| 数据集 | SocialMF | DiffNet | EGCL（v1 / v2 调优） |
|---|---|---|---|
| Ciao | 0.4014 / 0.2526 | 0.4674 / 0.2930 | 0.3499 / 0.2244（v1）；0.3398 / 0.2174（v2） |
| FilmTrust | 0.8361 / 0.7316 | 0.9124 / 0.8158 | 0.7343 / 0.6390（v1） |

> v2 仅在 Ciao 复跑：对比系数降至论文量级、δ 约束到 [1,3]，指标较 v1 略低，未追平基线。

> 上述为本机真实跑出的早期指标；论文公开表中 EGCL 领先基线，两者对照与差距分析见复现报告第五章。

## 7. 复现简化点与局限

1. **双层优化**：官方实现为权重生成器与模型参数两套优化器顺序更新；本复现按框架 BaseRunner
   的单优化器契约，退化为单一优化器统一更新全部参数，自适应正样本权重缺少显式约束。
2. **对比学习**：物品侧 Intra-CL（物品 × 物品，规模 M×M）为控制 CPU 内存未实现，保留用户侧与
   社交侧 Intra-CL；注意力 readout 简化为可学习层权重 softmax。
3. **社交域监督损失**：信任边加权平方损失折叠进社交 Intra-CL 一致性项。
4. **训练预算**：纯 CPU、短训练、超参未系统调优；EGCL 冷启动偏慢（前 2–3 epoch 近随机）。
   调优尝试（降对比系数、δ 加上界）未改善 Ciao 指标，瓶颈主要在骨干泛化与实现完整度；
   完整 SOTA 表现需 GPU、更长训练与完整模块实现后才能复现。

## 8. 信息

- 仓库链接：https://github.com/61-IC/EGCL-rechorus-repro
- 小组编号、组员姓名、学号：53_刘诗怡_24334084
