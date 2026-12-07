# 项目计划

> 最后更新：2026-12-06
> Presentation：2026-12-09（周三）。讲清楚项目内容、逻辑和指标，结果不要求完整。
> 最终提交：约 1–2 周后，具体日期待定。

## 一句话

检验 DeiT-Small 最后一层 [CLS] attention 能不能忠实地指出影响预测的图像区域。做法：用某种方法给 196 个 patch 排序，用训练集平均色遮住排名靠前的 patch，看原预测类别的 raw logit 掉多少。

## 时间线

| 日期 | 任务 | 产出 |
|---|---|---|
| 12/6（日）晚 | 建仓库；补装 timm（环境里只缺它）；下载数据集 | 仓库就绪 |
| 12/7（一） | 数据划分、计算平均色；训练线性头；提取 attention 并可视化；写遮挡函数；跑 attention / low / random 的 deletion 曲线（raw logit、margin） | 初步结果：准确率、attention 示例、第一条曲线 |
| 12/8（二） | 做 slides（提纲见 [docs/presentation_outline.md](docs/presentation_outline.md)）；有余力就加 Gradient×Input | slides |
| 12/9（三） | Presentation | |
| 12/10–12/12 | Vanilla Gradient、Gradient×Input、IG；在测试集上完整运行；bootstrap 置信区间；随机初始化实验 E1–E3 | 主要图表 |
| 12/13–12/15 | 时间允许的扩展（rollout、逐层 attention、trimap）；报告初稿 | 初稿 |
| 12/16 至截止 | 修改报告、补图、留缓冲 | 最终报告 |

## 范围

**核心（必须完成）**
- 冻结 encoder，训练线性头
- 排序方法：Attention（最后一层 CLS→patch，6 头平均）、Low-attention、Random（5 个种子）、Vanilla Gradient、Gradient × (Input − 平均色)、Integrated Gradients（baseline 为平均色图）
- 指标：Δ raw logit（主指标）、Δ margin、准确率下降 / 翻转率、Δ 概率、deletion 曲线面积
- 随机初始化：E1 比较解释图相似度；E2 在随机模型上重跑遮挡实验；E3 用随机模型的 attention 排序去遮挡训练好的模型

**时间允许再做**
- Attention Rollout、逐层 / 逐头 attention、trimap 前景分析
- Chefer et al. 2021、逐层随机化（E4）、单 patch 遮挡、换一种遮挡方式做稳健性检验

## 实验设计要点

- 排序只在原图上算一次；所有条件遮挡的 patch 数量相同；模型不变
- 遮挡比例从 0% 到 100%，每 5% 一档；表格报告 10% / 25% / 50%
- 梯度都对原预测类别的 raw logit 求；Gradient×Input 和 IG 按带符号的值排序
- 冻结 encoder 时，最后一层 attention 和分类头无关（对所有类别都一样），梯度则随类别变化，报告里要专门讨论
- 统计：按图配对，bootstrap 95% 置信区间加 Wilcoxon 检验；重点报效应大小，而不是 p 值
- 先在验证集上调试，最终数字只在测试集上跑一次；保存每张图在每个条件下的完整 logits

## 结果怎么解读

| 如果看到 | 说明 |
|---|---|
| attention > random，且接近梯度方法 | 最后一层 attention 是不错的重要性代理 |
| attention > random，但明显不如 IG / Gradient×Input | attention 部分可信，但缺了 value 向量、残差和类别信息 |
| attention ≈ random | attention 排序对影响力没有信息量 |
| 随机模型的 attention 排序同样有破坏力 | 效应来自图像统计而非学习，没通过 sanity check |
| 随机模型上效应消失、相关性接近 0 | attention 依赖学到的权重，通过 sanity check |
