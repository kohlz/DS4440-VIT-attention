# Presentation outline (2026-12-09, 4 minutes)

第 16 个上台，3:59–4:03，下一位紧接着上，算上换人实际只有 3 分半左右。5 页，每页 40–50 秒。
幻灯片文字用英文，"讲解"是给你自己看的要点。数字来自测试集（3669 张图，只跑了一次）；验证集上的结果几乎一样。
11 页的完整版在 git 历史里（commit 5d34e6c），写报告时可以用。

## 1. Do the patches a ViT attends to actually drive its predictions? (≈35 s)

- Attention maps are widely shown as "where the model looks", but attention weight ≠ influence
- Model: DeiT-Small, ImageNet-pretrained and frozen, with a linear head on Oxford-IIIT Pet (37 breeds, 92.4% test accuracy)
- Explanation under test: last-layer [CLS] → patch attention, averaged over the 6 heads

讲解：一句话点题，和前面几个"模型看哪里"的项目区分开：我们不画热力图，而是检验热力图能不能信。

## 2. The masking test (≈50 s)

Figure: a flow diagram (image → rank 196 patches → cover top k% with the mean colour → same model again → drop in logit)

- Cover the top-ranked k% of patches with the training-set mean colour, k = 0–100%
- Metric: drop in the raw logit of the predicted class. Probabilities saturate (a logit drop of 2.3 can move p only from 0.999 to 0.99)
- Rankings compared: attention, attention rollout, three gradient methods (vanilla gradient, Gradient × Input, Integrated Gradients), random
- A faithful ranking should hurt the prediction most

讲解：强调控制变量，各条件唯一的区别是"选哪些 patch"。raw logit 的理由一句话带过，用 0.999 → 0.99 的例子。

## 3. Result: attention wins overall, but its top patches don't matter (≈55 s)

Figure: `figures/methods_pretrained_test.png` (or the area plot `figures/area_pretrained_test.png`)

- Over the whole curve, covering by attention hurts the most: +1.69 logit over random (95% CI [1.65, 1.72]), ahead of all gradient methods
- But covering the 10 most-attended patches (5%) hurts *less* than covering 10 random ones (−0.13 [−0.14, −0.11]). Attention only pulls ahead after about 15%
- At small budgets Integrated Gradients and Gradient × Input are best (+0.28 and +0.16 over random at 5%)

讲解：这是全场最重要的一页。先说"整体最强"，再转折"但最前面的那几个没用"，引出下一页的原因。

## 4. Why: the top-attended patches are background "register" tokens (≈45 s)

- The 10 most-attended patches are only 32% pet, against 60% for an average patch (pet masks from the dataset's trimaps)
- They are the highest-norm tokens: about 4 tokens per image have more than twice the median norm, they are mostly background, and they take 31% of the [CLS] attention
- This matches the "register" tokens of Darcet et al. (2024): the model stores global information in uninformative background patches, so attention points there even though covering them changes little

讲解：这页解释了第 3 页的转折，是这次的新发现。图可以用 `figures/examples_pretrained_test.png` 里 attention 那一列，能看到最深的蓝色块落在背景上。

## 5. Sanity checks and next steps (≈35 s)

Figure: `figures/crossmodel_pretrained_test.png`

- Adebayo et al. (2018): randomize the weights; a good explanation must change
- Every method's ranking changes completely (|Spearman ρ| ≤ 0.13); the random model's attention, used on the trained model, adds only +0.24 over random (vs. +1.69). The effect comes from learning
- Next: drop the register tokens from the ranking and retest; layer-wise attention; report

讲解：E3 那张图最直观，红线（随机模型的 attention）贴着灰色虚线（随机），蓝线远在上面。下一步说一句就收尾。

## 备用（时间不够就不讲，被问到再说）

- Logit margin and flip rate tell the same story: attention and rollout first, then the gradient methods, random last (only IG and vanilla gradient swap places under the margin)
- On the random-init model itself (E2; 9.0% test accuracy, chance is 2.7%), Integrated Gradients still finds influential patches (+1.23 over random); attention barely does (+0.19)
- The methods disagree with each other: rank correlation between attention and IG is 0.05
- Single patches barely matter (32 validation images): the average drop from covering one patch is about zero (−0.06), and even an image's most influential patch moves the logit by only 0.46 (median) out of about 8.3
