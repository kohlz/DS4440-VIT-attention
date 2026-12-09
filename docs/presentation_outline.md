# Presentation outline (2026-12-09)

进度汇报：讲清楚问题、逻辑和指标。验证集上的初步结果已经有了（第 9、10 页）。先按 5–8 分钟准备，知道时长后再删减。
幻灯片文字用英文，"讲解"是给你自己看的要点。

## 1. Title

**Testing Attention in a Vision Transformer**
Do the patches a ViT attends to actually drive its predictions?

## 2. Motivation

- Attention maps are widely shown as "where the model looks"
- But attention weight ≠ influence: the output also depends on value vectors, residual connections, and the other layers
- Looking plausible ≠ being faithful to the model
- Question: if we cover the patches that attention marks as important, does the prediction change more than when we cover other patches?

讲解：这页的核心是把"attention 图看起来合理"和"attention 真的反映模型依赖什么"区分开。

## 3. Setup

- DeiT-Small, ImageNet-pretrained (12 layers × 6 heads, width 384); encoder frozen, new linear head 384 → 37
- Oxford-IIIT Pet: 37 cat and dog breeds, about 200 images each
- 224 × 224 input → 14 × 14 = 196 patches of 16 × 16 pixels
- Attention score of a patch = last-layer [CLS] → patch attention, averaged over the 6 heads

## 4. Core logic: the masking stress test

Image → score all 196 patches → cover the top k% with the training-set mean color → run the same model again → measure how much the output changes

- A faithful ranking should hurt the prediction the most when its top patches are covered
- Fair comparison: every method covers the same number of patches with the same color; the ranking is computed once on the original image; the model never changes

讲解：这是整个项目的核心逻辑，建议配一张流程图。强调控制变量：各条件之间唯一的区别是"选哪些 patch"。

## 5. Rankings compared

- Attention (most-attended first)
- Attention rollout (Abnar & Zuidema, 2020): attention multiplied through all 12 layers
- Controls: low-attention (least-attended first) and random (5 seeds)
- Gradient-based, the stronger competitors:
  - Vanilla Gradient: how sensitive the logit is to each patch
  - Gradient × (Input − mean color): first-order estimate of the logit drop if that patch is covered
  - Integrated Gradients with the mean-color image as baseline

讲解：随机太容易赢，梯度方法才是真正的对手。Gradient × (Input − mean color) 正好近似"遮掉这个 patch 后 logit 会降多少"，和我们的遮挡操作直接对应。

## 6. Metrics

- Primary: drop in the raw logit of the originally predicted class c, i.e. z_c(x) − z_c(x_masked)
- Why not only accuracy? Accuracy is 0 or 1 per image, and probability saturates: if c's logit falls by 2.3 while the others stay fixed, p only moves from 0.999 to 0.99
- Logit margin z_c − max_{j≠c} z_j: unaffected when all logits shift together; shows how close the prediction is to flipping
- Also reported: accuracy drop / flip rate, probability drop
- Deletion curve: effect vs. fraction covered (0–100%); its area gives one number per method
- The same images are used for every method, so comparisons are paired; 95% bootstrap confidence intervals

讲解：这页要讲清楚为什么主指标是 raw logit，用 0.999 → 0.99 的例子最直观。

## 7. Sanity check (Adebayo et al., 2018)

- Idea: an explanation that barely changes when the model's weights are randomized cannot be explaining what the model learned
- E1: compare the attention maps of the trained and a randomly initialized DeiT-Small (Spearman rank correlation)
- E2: rerun the masking test on the random model (with its own linear head; 13% validation accuracy, chance is 2.7%), so raw logits matter more than accuracy there
- E3: use the random model's attention to choose which patches to cover on the trained model
- Note: with a frozen encoder, last-layer attention does not depend on the classification head at all. It is the same for every class, while gradients are class-specific

讲解：E3 的逻辑：如果随机模型的 attention 排序也能同样"伤害"训练好的模型，说明训练模型的 attention 没带来学到的信息。

## 8. Hypotheses and how to read the results

| If we see | It means |
|---|---|
| Attention > random, close to gradient methods | Last-layer attention is a reasonable importance proxy |
| Attention > random, but well below IG / Gradient × Input | Attention is partly faithful; it misses value vectors, residual paths, and class information |
| Attention ≈ random | The attention ranking carries no information about influence |
| The random model's attention hurts the trained model just as much | The effect comes from image statistics, not learning |
| The effect disappears for the random model | Attention depends on learned weights |

## 9. Preliminary results: the masking test

Validation set, 736 images. Figures: `figures/methods_pretrained_val.png`, `figures/area_pretrained_val.png`; examples in `figures/examples_pretrained_val.png`.

- Linear probe: 92.4% test accuracy (94.6% on the validation split, which was also used to pick the epoch)
- Over the whole curve, covering by attention hurts the most: average logit drop 3.96 vs. 2.32 for random (paired difference +1.63, 95% CI [1.56, 1.70]). Rollout 3.88, vanilla gradient 3.41, IG 3.16, Gradient × Input 2.77
- But the very top of the attention ranking does not matter: covering the 10 most-attended patches (5%) hurts *less* than covering 10 random patches (−0.13 logit). Attention only pulls ahead after about 15%
- At small budgets IG and Gradient × Input are best: +0.30 and +0.19 over random at 5%

讲解：两个要点。整体看 attention 最强，甚至强过梯度方法；但它排在最前面的那几个 patch 并不重要，只遮前 10% 时梯度方法更好。数字以 PLAN.md 为准，测试集上的最终数字还没跑。

## 10. Preliminary results: sanity checks

Figures: `figures/rank_similarity_pretrained_val_vs_random_seed0_val.png`, `figures/crossmodel_pretrained_val.png`.

- E1: every method's ranking changes completely when the weights are randomized (Spearman ρ between −0.11 and 0.00), so all of them pass
- E2: on the random model, IG still finds the patches that matter (+1.23 over random); attention barely does (+0.15)
- E3: the random model's attention, used on the trained model, adds only +0.28 over random, against +1.63 for the trained model's own attention. The effect comes from learning
- The methods disagree with each other: rank correlation between attention and IG is 0.04

讲解：E3 那张图最直观：红线（随机模型的 attention）几乎贴着灰色虚线（随机），蓝线（训练模型自己的 attention）远在上面。

## 11. Next steps

- Why is the top of the attention ranking unimportant? Check whether the most-attended patches lie on the background (trimap masks) or are high-norm "register" tokens (Darcet et al., 2024)
- Layer-wise attention: which layer's attention is most faithful?
- Final numbers on the test set, run once
- Report
