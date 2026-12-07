# Presentation outline (2026-12-09)

进度汇报：讲清楚问题、逻辑和指标。有初步结果就放，没有就讲预期。先按 5–8 分钟准备，知道时长后再删减。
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
- E2: rerun the masking test on the random model; its accuracy is at chance, so only raw logits are meaningful there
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

## 9. Preliminary results (if ready)

- Linear-probe validation accuracy
- Example attention maps on a few pets
- First deletion curve: attention vs. low-attention vs. random

## 10. Next steps

- Gradient-based methods; full test-set runs with confidence intervals
- Random-initialization experiments (E1–E3)
- Report
