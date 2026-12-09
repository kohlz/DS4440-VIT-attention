# 项目计划

> 最后更新：2026-12-08
> Presentation：2026-12-09（周三）。讲清楚项目内容、逻辑和指标，结果不要求完整。
> 最终提交：约 1–2 周后，具体日期待定。

## 一句话

检验 DeiT-Small 最后一层 [CLS] attention 能不能忠实地指出影响预测的图像区域。做法：用某种方法给 196 个 patch 排序，用训练集平均色遮住排名靠前的 patch，看原预测类别的 raw logit 掉多少。

## 进度（12/8）

核心实验全部完成，验证集（736 张图）和测试集（3669 张图，只跑了一次）都有：线性头、6 种排序方法、5 个指标、随机初始化实验 E1–E3、配对 bootstrap 置信区间和 Wilcoxon 检验。还查清了"attention 排最前面的 patch 为什么不重要"（见下面结果 2）。

## 最终结果（测试集，3669 张图）

测试集结果和验证集几乎一样，下面验证集部分的结论全部成立。表在 `results/table_pretrained_test.md`，图是 `figures/*_pretrained_test.png`。

| 方法 | 曲线面积 | 比随机多（配对） | 遮 5% 时比随机多 |
|---|---|---|---|
| Attention（最后一层） | 3.99 [3.94, 4.04] | +1.69 [1.65, 1.72] | −0.13 [−0.14, −0.11] |
| Attention rollout | 3.89 [3.83, 3.95] | +1.59 [1.55, 1.63] | +0.08 [0.06, 0.11] |
| Vanilla gradient | 3.37 [3.32, 3.42] | +1.07 [1.03, 1.10] | −0.03 [−0.05, −0.01] |
| Integrated Gradients | 3.16 [3.12, 3.20] | +0.86 [0.84, 0.88] | +0.28 [0.25, 0.30] |
| Gradient × (input − 平均色) | 2.73 [2.70, 2.77] | +0.43 [0.41, 0.45] | +0.16 [0.14, 0.18] |
| 随机模型的 attention（E3） | 2.54 [2.50, 2.58] | +0.24 [0.22, 0.27] | −0.03 [−0.05, −0.02] |
| 最低 attention 优先 | 2.40 [2.37, 2.43] | +0.10 [0.08, 0.12] | −0.03 [−0.04, −0.02] |
| Random（5 个种子） | 2.30 [2.27, 2.33] | 0 | 0 |

- Attention 遮 10% 时和随机一样（−0.02 [−0.04, 0.00]），15% 时才领先（+0.21）。
- 背景和高范数 token：attention 前 10 名只有 32% 是宠物（平均每个 patch 60%）；每张图约 4 个范数超过中位数 2 倍的 token，拿走 31% 的 attention（`results/top_patches_pretrained_test.csv`）。
- E1：所有方法 |ρ| ≤ 0.13。E2（随机模型，测试集准确率 9.0%）：IG +1.23，Gradient × Input +0.25，attention +0.19，rollout −0.08，vanilla gradient −0.01。
- 方法之间：attention 和 IG 的 ρ 只有 0.05。

## 初步结果（验证集）

所有比较都是同一批图片上的配对比较，括号里是 95% bootstrap 置信区间。图在 `figures/`，表在 `results/table_*.md`。

**模型。** 线性头测试集准确率 92.4%（验证集 94.6%，但 epoch 是按验证集选的，所以偏乐观）。随机初始化模型的线性头只有 13.0%（瞎猜是 2.7%）。

**1. 从整条曲线看，attention 遮挡的破坏力最强**（`figures/area_pretrained_val.png`）。下表是 0–100% 遮挡曲线下的面积，也就是 logit 平均掉多少：

| 方法 | 面积 | 比随机多（配对） |
|---|---|---|
| Attention（最后一层） | 3.96 [3.84, 4.08] | +1.63 [1.56, 1.70] |
| Attention rollout | 3.88 [3.75, 4.02] | +1.55 [1.46, 1.64] |
| Vanilla gradient | 3.41 [3.30, 3.52] | +1.08 [1.00, 1.16] |
| Integrated Gradients | 3.16 [3.06, 3.25] | +0.83 [0.78, 0.89] |
| Gradient × (input − 平均色) | 2.77 [2.69, 2.85] | +0.45 [0.40, 0.49] |
| 随机模型的 attention（E3） | 2.61 [2.52, 2.70] | +0.28 [0.22, 0.34] |
| 最低 attention 优先 | 2.43 [2.36, 2.49] | +0.10 [0.05, 0.16] |
| Random（5 个种子） | 2.32 [2.26, 2.40] | 0 |

**2. 但 attention 排在最前面的 patch 并不重要**（`figures/methods_pretrained_val.png`）。
- 只遮 5%（10 个 patch）时，按 attention 遮比随机遮**少**掉 0.13 [0.11, 0.16] 个 logit；遮 10% 时和随机一样（+0.02 [−0.02, +0.07]）；遮到 15% 以后 attention 才开始领先。
- 小比例时最好的是 IG（5% 时比随机多掉 0.30 [0.25, 0.35]）和 Gradient × Input（+0.19 [0.15, 0.24]）。
- 反过来看：只留下 attention 最高的 10% 时，logit 比只留随机 10% 多掉 1.01 [0.88, 1.14]。
- **原因（12/8 查过，`src/top_patches.py`，`results/top_patches_pretrained_val.csv`）：attention 最高的几个 patch 大多落在背景上，而且是高范数 token。**
  - 用数据集自带的 trimap 算每个 patch 里宠物的占比。attention 最高的 10 个 patch 只有 31% [30%, 33%] 是宠物，而平均每个 patch 有 58%。attention 第一名的 patch 只有 23% 是宠物。
  - 其他方法的前 10 名都偏向宠物：rollout 68%，IG 66%，Gradient × Input 64%。这也说明 trimap 和 patch 是对齐的。
  - 看进入最后一层的 patch token 的范数：attention 前 10 名在各自图里的范数排名平均是 0.96（1 = 最高）。每张图大约有 4 个 token 的范数超过中位数的 2 倍，它们 78% 是背景，却拿走了 31% 的 [CLS] → patch attention。64% 的图里，attention 第一名就是范数最大的那个 token。
  - 这和 Darcet et al. (2024) 说的"寄存器式" token 一致：模型把全局信息存在没什么内容的背景 patch 上，所以 attention 指向那里，但遮掉它们影响不大。遮到 25% 时 attention 选的 patch 又回到 62% 是宠物，所以整条曲线上 attention 还是最强。
  - 下一步可以做：从 attention 排序里去掉高范数 token 再测一次。

**3. 各方法给出的排序几乎互不相关。** Attention 和 IG 的 Spearman ρ 只有 0.04。Attention 和 rollout 是 0.33，和 vanilla gradient 是 0.36。IG 和 Gradient × Input 是 0.44。

**4. Sanity checks（Adebayo et al., 2018）**
- E1：5 种方法在训练模型和随机初始化模型上的排序相关都接近 0（|ρ| ≤ 0.11）。都依赖学到的权重，**通过**。
- E2：在随机模型上重跑遮挡，IG 依然远好于随机（面积 +1.23 [1.20, 1.27]），Gradient × Input 略好（+0.27），attention 只略好（+0.15 [0.12, 0.19]）。rollout 和 vanilla gradient 与随机没有区别。IG 对任何模型都在解释"模型实际算的东西"；attention 的作用是训练出来的。
- E3：用随机模型的 attention 排序去遮训练好的模型，只比随机多掉 0.28，而训练模型自己的 attention 多掉 1.63。效果主要来自学习，**通过**。

**5. 单个 patch 几乎不起作用**（`src/sanity_checks.py` 和 32 张图的诊断）。
- 单独遮一个 patch，logit 平均几乎不变（−0.06）。每张图影响最大的那个 patch 一般也只让 logit 掉 0.46，而原 logit 约 8.3。
- 没有哪种方法能预测单个 patch 的效果（|r| < 0.1）。
- Gradient × Input 对"把一个 patch 往平均色移 1%"预测得很准（r = 0.97，大小比 1.00），完全遮住时 r 只有 0.08。一阶近似只在小扰动下成立。

## 时间线

| 日期 | 任务 | 状态 |
|---|---|---|
| 12/6（日）晚 | 建仓库；补装 timm；下载数据集 | ✅ |
| 12/7（一） | 数据划分、平均色、线性头；全部排序方法；验证集上的 deletion 曲线；E1–E3；配对统计 | ✅ 提前完成 |
| 12/8（二） | 修代码审查发现的问题；trimap / token 范数检查（解释了结果 2）；提纲压缩成 4 分钟 5 页；测试集正式运行 | ✅ |
| 12/9（三） | Presentation（4 分钟，第 16 个，3:59–4:03） | |
| 12/10–12/12 | 去掉高范数 token 后重测 attention；逐层 attention | |
| 12/13–12/15 | 报告初稿 | |
| 12/16 至截止 | 修改报告、补图、留缓冲 | |

## 范围

**核心（验证集上已完成）**
- 冻结 encoder，训练线性头
- 排序方法：Attention（最后一层 CLS→patch，6 头平均）、Low-attention、Random（5 个种子）、Vanilla Gradient、Gradient × (Input − 平均色)、Integrated Gradients（baseline 为平均色图）。另外加了 Attention Rollout
- 指标：Δ raw logit（主指标）、Δ margin、准确率 / 翻转率、Δ 概率、deletion 曲线面积
- 随机初始化：E1 比较排序相似度；E2 在随机模型上重跑遮挡实验；E3 用随机模型的 attention 排序去遮挡训练好的模型

**时间允许再做**
- 去掉高范数 token 后的 attention 排序（trimap 和 token 范数分析 12/8 已做）
- 逐层 / 逐头 attention（`--methods attention_l0,...,attention_l11` 已经支持）
- Chefer et al. 2021、逐层随机化（E4）、换一种遮挡方式（如模糊）做稳健性检验

## 实验设计要点

- 排序只在原图上算一次；所有条件遮挡的 patch 数量相同；模型不变
- 遮挡比例从 0% 到 100%，每 5% 一档；表格报告 10% / 25% / 50%
- 梯度都对原预测类别的 raw logit 求；Gradient×Input 和 IG 按带符号的值排序
- 冻结 encoder 时，最后一层 attention 和分类头无关（对所有类别都一样），梯度则随类别变化，报告里要专门讨论
- 统计：按图配对，bootstrap 95% 置信区间加 Wilcoxon 检验；重点报效应大小，而不是 p 值
- 先在验证集上调试，最终数字只在测试集上跑一次；保存每张图在每个条件下的完整 logits

**实现上的决定（12/7）**
- IG 用 128 步，不是 32 步：completeness 误差从 6.8% 降到 1.4%；和 256 步相比，排序的 Spearman 从 0.95 提高到 0.99
- 开 TF32 加速：和全 float32 相比排序几乎不变（Spearman ≥ 0.9998），速度快一倍
- 预处理是 resize 256 → 中心裁 224（裁剪比 0.875，和 DeiT 论文一致）；timm 对这组权重的默认值是 0.9。线性头是在我们的预处理上训练的，所以不影响结论
- 线性头不用 weight decay（12/8 删掉了扫描）：最好的 epoch 是第 10 轮，这时 1e-4 到 0.1 的 weight decay 都还没起作用，5 个取值结果完全一样。保存的线性头和之前完全相同
- 线性头的 epoch 是按验证集准确率选的，所以验证集的 94.6% 偏乐观，测试集的 92.4% 才是无偏的数字。最终的遮挡实验在测试集上跑，不受影响
- 快速测试（`--limit` 或只选部分 `--methods`）的输出名会自动加后缀，不会覆盖完整运行的结果

## 结果怎么解读

| 如果看到 | 说明 |
|---|---|
| attention > random，且接近梯度方法 | 最后一层 attention 是不错的重要性代理 |
| attention > random，但明显不如 IG / Gradient×Input | attention 部分可信，但缺了 value 向量、残差和类别信息 |
| attention ≈ random | attention 排序对影响力没有信息量 |
| 随机模型的 attention 排序同样有破坏力 | 效应来自图像统计而非学习，没通过 sanity check |
| 随机模型上效应消失、相关性接近 0 | attention 依赖学到的权重，通过 sanity check |

**目前看到的情况不完全落在任何一行，而是取决于遮多少。** 遮得多时 attention 最强，甚至超过梯度方法。只遮最前面的 5–10% 时，attention 不比随机好，梯度方法反而更好。Sanity check 方面，attention 通过了（E1、E3），作用来自训练。
