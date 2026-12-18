---
title: "Testing Attention in a Vision Transformer"
subtitle: "DS4440 Final Report | Haozhe Zhu"
---

# Abstract

Attention maps are often used to show what a Vision Transformer relies on. To test this, a deletion test is run on DeiT-Small, which stays frozen under a linear classifier for the 37 breeds of the Oxford-IIIT Pet dataset. Image patches are ranked by the last-layer [CLS] attention, by three gradient-based methods, by single-patch occlusion, or at random; then the top-ranked patches are masked with the training-set mean colour, and the drop in the raw logit of the predicted class is measured on 3,669 test images. Over the whole deletion curve, attention removes more evidence than any other ranking: its drop is 1.69 logits larger than random, against 1.35 for occlusion and 0.86 for Integrated Gradients. However, its very top patches hurt less than random ones. Only 32% of the ten most-attended patches lie on the pet, and most of them are high-norm "register" tokens that the model uses as scratch space. Moving these tokens to the end of the ranking, or using the attention of blocks 3 to 10 rather than the last block, removes most of this weakness. In a second test, the [CLS] attention weights are shuffled while the model runs; in any single block, this changes at most 4.7% of predictions. Attention therefore correlates with importance, but the output does not depend on how the [CLS] attention is distributed. A sanity check with random weights shows that the effect of attention comes from training.

# 1. Introduction

To interpret the prediction of a Transformer, its attention weights are usually drawn as a heatmap: the deeper the colour, the more the model is thought to be "looking at" that region. In a Vision Transformer (ViT), the usual choice is the attention from the [CLS] token to the image patches in the last layer. However, attention is just a set of weights computed inside the model. It describes how information is mixed, rather than which input regions the prediction relies on. This question has been argued in NLP: Jain and Wallace (2019) found that shuffling attention weights often leaves the output unchanged, while Wiegreffe and Pinter (2019) argued that attention can still work as an explanation under certain conditions. For images, there is a more straightforward test: mask the regions marked by attention and see if the prediction changes. If attention is a faithful explanation, masking the most-attended regions should hurt the prediction more than masking other regions.

This project runs that test on DeiT-Small (Touvron et al., 2021) with the Oxford-IIIT Pet dataset (Parkhi et al., 2012). Patches are masked in the order given by attention, and the damage is compared with orders from gradient-based methods, from single-patch occlusion, and from random choice. The main comparison follows the deletion metric (Samek et al., 2017; Petsiuk et al., 2018), measured on raw logits rather than accuracy, and the sanity checks follow Adebayo et al. (2018). Two unexpected results led to follow-up analyses: where the top-ranked patches lie, and how attention behaves in each block. Finally, the attention weights are shuffled inside the model, as Jain and Wallace (2019) did, to see if the output depends on them at all.

The main findings are:

- **Attention is the strongest ranking over the whole curve, but its top patches are not important.** Masking the top 5% of patches by attention hurts slightly less than masking random patches. Single-patch occlusion is much stronger at small budgets, and the gradient-based methods fall in between.
- **The most-attended patches are mostly background "registers".** They are high-norm tokens of the kind described by Darcet et al. (2024). Removing them from the ranking explains most of the weak start, and the model keeps such tokens even after they are masked.
- **The weakness only appears in the last two blocks.** The attention of blocks 3 to 10 points at the pet and beats random from the first 5%. Block 10 is more faithful than the last block (+2.32 vs. +1.69).
- **The output does not depend on the [CLS] attention pattern.** Shuffling or flattening it in any single block changes at most 4.7% of predictions. Attention passes the random-weight sanity checks, so its link to importance is learned; however, the attention weights are not what the prediction rests on.

# 2. Experimental Setup

## 2.1 Model and data

In this project, DeiT-Small (`deit_small_patch16_224` in the timm library) is used, a ViT model pretrained on ImageNet-1k. It has 12 blocks with 6 attention heads each and a width of 384. Each 224 × 224 image is cut into 14 × 14 = 196 patches of 16 × 16 pixels, and a [CLS] token is added. To keep the tested attention exactly that of the pretrained model, the encoder is frozen; only a linear layer (384 → 37) is trained on the [CLS] feature after the final LayerNorm.

The Oxford-IIIT Pet dataset contains 37 cat and dog breeds. The official training-and-validation set (3,680 images) is split into 2,944 training and 736 validation images, stratified by breed with a fixed seed. The official test set (3,669 images) is used only for the final numbers. Images are resized to 256 pixels and centre-cropped to 224, as in the DeiT evaluation. The linear layer is trained with AdamW (learning rate 10^-3^, batch size 256, no weight decay), and the epoch with the best validation accuracy is kept (epoch 10). Test accuracy is 92.4%, against 2.7% for guessing.

All methods were developed on the validation set. Every number in this report comes from the test set, and the validation set gives the same conclusions.

## 2.2 Patch rankings

Each method scores every patch once, on the clean image and for the class the model predicts there (class *c*, with raw logit *z~c~*). Patches are then masked from the highest score down.

- **Attention:** the attention probabilities from the [CLS] query to the 196 patch keys in the last block, averaged over the 6 heads. Section 3.3 uses the same score for every block.
- **Attention rollout** (Abnar and Zuidema, 2020): head-averaged attention multiplied through all blocks, with the residual connection modelled as (A + I) / 2.
- **Lowest attention first:** the attention ranking in reverse, as a control.
- **Vanilla gradient** (Simonyan et al., 2014): the L2 norm of ∂*z~c~*/∂*x* over the pixels of each patch.
- **Gradient × (input − mean):** the gradient times the difference between the image and the mean colour, summed over each patch. This is a first-order estimate of how much *z~c~* drops when that patch alone is masked.
- **Integrated Gradients** (Sundararajan et al., 2017): gradients averaged over 128 steps on the straight path from the mean-colour image to the real image, multiplied by the same difference and summed over each patch. With 128 steps, the scores add up to within 1.4% of the logit difference they should explain.
- **Occlusion** (Zeiler and Fergus, 2014): each patch is masked alone, and the drop in *z~c~* is measured directly. It needs 196 forward passes per image but no gradients. I added this method after the presentation as a reference that does not rely on gradients.
- **Random:** uniform random scores, repeated with 5 seeds and averaged per image.

Figure 1 shows the attention and Integrated Gradients scores for four test images, together with the masked images.

![Four test images (rows). Columns 2–3: patch scores, where darker blue means masked earlier. Columns 4–5: the image after masking the top 25% of patches by attention, and 25% chosen at random.](figures/examples.jpg){width=6.3in}

## 2.3 Deletion test

To mask a patch, it is covered with the mean colour of the training images (RGB ≈ 0.48, 0.45, 0.40). For each ranking, the top *k* patches are masked, with *k* from 0% to 100% of the patches in steps of 5% (5% is 10 patches). The model is the same in every condition, and every condition masks the same number of patches; only the choice of patches is different. The rankings are computed once and are not updated as patches are masked.

The main measure is the drop in the raw logit *z~c~* of the originally predicted class. As suggested in the instructor's feedback, the raw logit is finer than accuracy, and unlike the probability it does not saturate. The margin over the next class, the probability, and the rate of changed predictions were also recorded; they give the same ordering of methods. To summarise a whole curve, its area is divided by its length, which gives the average drop over 0–100% masked.

Each method is compared with random on the same images. For every image, the drop with random patches is subtracted from the drop with the method's patches, at each *k* and for the whole curve. The mean of these paired differences is reported with a 95% bootstrap confidence interval (2,000 resamples), and a Wilcoxon signed-rank test is run on the curve areas. With 3,669 images the intervals are narrow, and they are given in the tables. For the curve areas, every method differs from random with *p* < 0.001.

## 2.4 Sanity checks with random weights

Following Adebayo et al. (2018), the encoder is replaced with a randomly initialised DeiT-Small. Every weight of the vision model (patch embedding, attention, and MLP layers) is random, and only a new linear layer is trained on top (9.0% test accuracy). Three checks are run:

- **E1:** the per-image Spearman correlation between each method's ranking on the trained model and on the random model.
- **E2:** the deletion test repeated on the random model.
- **E3:** the random model's attention ranking used to mask patches for the trained model.

## 2.5 Follow-up analyses

- **Where the top patches lie.** The dataset's trimaps mark each pixel as pet, outline, or background. They get the same resize and crop as the images, and each patch gets the share of its pixels that are pet or outline.
- **High-norm tokens.** For each patch, the L2 norm of its 384-dimensional token entering the last block is measured. A token counts as high-norm when its norm is more than twice the median of its image. This threshold was fixed on the validation set before the removal test below, and it selects about 4.1 tokens per image.
- **Register removal.** One ranking keeps the attention order but moves the high-norm tokens to the end; another ranks patches by norm alone.
- **Every block.** The attention ranking is repeated with the [CLS] attention of each of the 12 blocks.
- **Shuffling attention.** This test was suggested in the instructor's feedback on the presentation. Following Jain and Wallace (2019), the attention probabilities of one block are changed while the model runs on the clean image, and the change in output is measured. There are four interventions: (i) shuffle the [CLS] row's weights on the 196 patches, with one shuffle per image shared by the heads; (ii) the same, but the high-norm tokens keep their weights; (iii) make the [CLS] row uniform with the same total; (iv) shuffle every row. Each shuffle is repeated with 5 seeds. In the last block, (i) and (iv) are the same intervention, because only the [CLS] token reaches the classifier.

# 3. Results and Discussion

## 3.1 Attention wins overall but fails at the start

Figure 2 shows the deletion curves, and Table 1 shows the differences from random. Over the whole curve, attention removes the most evidence: the logit drops 1.69 more than with random patches, followed by rollout (+1.59) and occlusion (+1.35). With half of the patches masked, accuracy falls to 63.3% when attention chooses them, but only to 87.2% when they are chosen at random.

![Deletion curves on the test set: mean drop in the raw logit of the predicted class as more patches are masked. Shaded bands are 95% bootstrap intervals (mostly narrower than the lines).](../../figures/methods_pretrained_test.png){width=6.5in}

However, the start of the curve is different (Figure 3). With 5% of the patches masked, attention is below random (−0.13), and it only reaches random at 10%. In other words, its highest-scoring patches matter less than average ones. Occlusion is the best ranking at small budgets by a wide margin (+0.90 at 5%), and it stays in front until about 40% masked. Integrated Gradients (+0.28) and Gradient × Input (+0.16) beat attention at 5%, while the vanilla gradient is no better than random. The rate of changed predictions gives the same ordering of methods.

| Ranking | 5% | 10% | 25% | 50% | Whole curve |
|---|---|---|---|---|---|
| Attention (last block) | −0.13 | −0.02 | +0.82 | +2.43 | **+1.69** [1.65, 1.72] |
| Attention rollout | +0.08 | +0.31 | +1.12 | +2.27 | +1.59 [1.55, 1.63] |
| Occlusion | **+0.90** | **+1.08** | **+1.56** | +1.96 | +1.35 [1.32, 1.39] |
| Vanilla gradient | −0.03 | +0.07 | +0.57 | +1.49 | +1.07 [1.03, 1.10] |
| Integrated Gradients | +0.28 | +0.46 | +0.85 | +1.21 | +0.86 [0.84, 0.88] |
| Gradient × (input − mean) | +0.16 | +0.30 | +0.59 | +0.69 | +0.43 [0.41, 0.45] |
| Lowest attention first | −0.03 | +0.01 | +0.11 | −0.00 | +0.10 [0.08, 0.12] |
| *Random (absolute drop)* | *0.54* | *0.81* | *1.08* | *1.35* | *2.30* |

: Table 1. Drop in the raw logit beyond that of random patches on the same images (test set, 3,669 images), at four amounts masked and averaged over the whole curve (95% CI). The last row gives random's own drop for scale; masking all patches lowers the logit by 8.57.

![The first half of the deletion curve, shown as the difference from random on the same images (the dashed line at 0). Shaded bands are 95% bootstrap intervals.](../../figures/occlusion_pretrained_test_occlusion.png){width=5.2in}

The methods also disagree on which patches matter. The mean per-image Spearman correlation between the attention and Integrated Gradients rankings is only 0.05. Attention correlates at 0.33 with rollout and 0.35 with the vanilla gradient, and Integrated Gradients correlates at 0.43 with Gradient × Input. This agrees with Jain and Wallace (2019), who found that attention weights in NLP models are only weakly correlated with gradient-based and leave-one-out measures of importance; single-patch occlusion is the image version of leaving one token out.

**On gradient-based methods.** Gradients are known to be noisy and counterintuitive on images (Smilkov et al., 2017; Adebayo et al., 2018; Kindermans et al., 2019), and the results here agree. A gradient describes the effect of a tiny change, while masking a patch is a large change. On 64 test images, Gradient × Input predicted the effect of moving one patch 1% of the way to the mean colour almost exactly (correlation 0.96), but not the effect of masking it completely (correlation −0.01). Over all test images, none of the rankings predicts the drop from masking a single patch (|r| ≤ 0.05). For this reason, the gradient methods are treated as comparisons rather than ground truth, and occlusion serves as a reference without gradients. Occlusion has its own limit: it scores each patch alone. Masking a single patch changes the logit very little (the largest single-patch drop is 0.48 per image on average, against a drop of 8.57 when every patch is masked), and occlusion ignores how patches add to or replace each other. This is one likely reason why attention, which spreads over the whole pet at larger budgets, overtakes occlusion after about 40%.

## 3.2 Why the top patches do not matter: registers

Two properties explain the weak start. First, the most-attended patches lie on the background (Table 2). Only 32% of the ten most-attended patches are on the pet, while an average patch is 60% pet, and every other method picks mostly pet patches. With 25% masked (49 patches), attention's choice is back to 63% pet, which fits its strong performance later in the curve.

| Ranking | Top 10 on the pet | Top 49 on the pet |
|---|---|---|
| All patches (= random) | 60% | 60% |
| Attention (last block) | **32%** | 63% |
| Vanilla gradient | 45% | 57% |
| Gradient × (input − mean) | 65% | 64% |
| Integrated Gradients | 67% | 66% |
| Attention rollout | 71% | 72% |

: Table 2. Share of the top-ranked patches that lies on the pet, from the dataset's trimaps (test set). All 95% intervals are within ±1 percentage point.

Second, these patches are unusual inside the model. Each patch token is a vector of 384 numbers, and a few of them are much longer than the rest. About 4.1 tokens per image have more than twice the median norm. They are 78% background, yet they receive 31% of the last block's [CLS] attention; in 62% of images, the most-attended patch is the token with the largest norm. This matches the "registers" described by Darcet et al. (2024): large Vision Transformers reuse a few low-information background patches as scratch space, write global information into them, and read it back later. Figure 4 shows examples.

![The ten most-attended patches (blue squares) in three test images. The yellow line is the pet outline from the trimap. Most of the selected patches lie on plain background.](../../figures/slides/register_examples.png){width=6.3in}

If this explanation is right, the information in these patches comes from elsewhere in the image, so their own pixels should matter little. Three tests support it (Figure 5):

- **Masking the high-norm tokens first hurts less than masking random patches** (−0.15 at 5%). Their pixels carry little of the evidence.
- **Moving them to the end of the attention ranking removes most of the weak start.** The difference from random rises from −0.13 to −0.02 at 5% and from −0.02 to +0.12 at 10%, and the whole curve improves from +1.69 to +1.81. However, this does not explain everything. The next ten patches are still only 41% pet and have almost as high a norm (mean within-image norm rank 0.91), just below the threshold; the norm is continuous, and the factor of two is an arbitrary cut. Even without these tokens, attention stays well below Integrated Gradients and occlusion at 5%.
- **The model keeps its scratch space after masking.** The ten most-attended patches contain almost all high-norm tokens (4.11 of 4.13 per image). After they are masked, the image still has about 4.2 high-norm tokens, and they still receive 28% of the [CLS] attention. Of the masked high-norm tokens, 45% stay high-norm although they now show only the mean colour, and 55% of the high-norm tokens after masking are at new positions. Masking ten random patches also moves many of them (41% at new positions), so their positions are not stable in general.

![Attention with the high-norm tokens moved to the end of the ranking, compared with the original attention ranking, the ranking by token norm alone, and Integrated Gradients (difference from random, test set).](../../figures/registers_pretrained_test_registers.png){width=5.2in}

## 3.3 Attention in every block

The weak start only appears at the end of the network (Figure 6). In blocks 3 to 10, the ten most-attended patches are 61–78% pet, and masking the top 5% already beats random (+0.02 to +0.19). In blocks 11 and 12, the share on the pet drops to 34% and 32%, and both blocks fall below random at 5%. Block 1, whose attention carries almost no information yet, is below random over the whole curve. Over the whole curve, the most faithful attention comes from block 10 (+2.32), well above the last block (+1.69) that is usually shown. High-norm tokens appear from block 6 onwards (about 3 to 5 per image), and the last block gives them its largest share of attention (31%). No block reaches Integrated Gradients or occlusion at 5%; the best one is block 7, with +0.19.

![Attention of each block used as the ranking (test set). Left: whole-curve difference from random. Middle: difference from random with the top 5% masked. Right: share of the ten most-attended patches on the pet; the dashed line is the share of all patches. Error bars are 95% intervals.](../../figures/layers_pretrained_test_layers.png){width=6.5in}

## 3.4 Shuffling the attention weights

The deletion test changes the image and keeps the model. The shuffling test does the opposite: the image is kept, and the attention of one block is changed while the model runs (Figure 7). The results are clear:

- **Shuffling the [CLS] attention of any single block changes at most 4.7% of predictions** (block 10). In blocks 1 to 6, it changes fewer than 1%.
- **In the last block, which gives the attention used as the explanation, shuffling changes 3.7% of predictions, and the logit of the predicted class even rises by 0.24 on average.** Making the [CLS] row uniform has almost the same effect (3.4% changed, logit +0.28). For all three [CLS]-row interventions, the mean total variation distance between the output distributions stays at 0.06 or less in every block.
- **When the high-norm tokens keep their weights in the last block, the effect becomes even smaller** (2.4% changed, logit almost unchanged). So the part of the last-layer [CLS] attention that matters most to the output is the share given to the registers.
- **Shuffling every row has its largest effect in the early blocks** (block 2: 10.1% of predictions changed, mean logit drop 1.17). How patches attend to each other early on matters; where the [CLS] token reads from does not.

![Changing the attention of one block while the model runs (test set, 5 shuffles per image). Left: mean drop in the logit of the predicted class. Right: share of images whose prediction changes. In the last block, shuffling the [CLS] row and shuffling every row are the same intervention.](../../figures/permute_attention_pretrained_test.png){width=6.5in}

By the standard of Jain and Wallace (2019), the [CLS] attention distribution is therefore not what the output depends on. Together with Section 3.1, this separates two claims: the attention ranking does find patches whose removal hurts (correlation), but the attention weights themselves are not the cause of the prediction. In the later blocks, each token already mixes information from the whole image, so it makes little difference which tokens the [CLS] token reads from. One caveat applies: only one block is changed at a time, and the later blocks may partly make up for the change.

## 3.5 Sanity checks

Attention passes the random-weight checks (Figure 8):

- **E1:** For every method, the rankings of the trained and the random model are unrelated (mean per-image |ρ| ≤ 0.13).
- **E2:** On the random model, the deletion advantage of attention almost disappears (+0.19), and rollout and the vanilla gradient are no better than random. Integrated Gradients still clearly beats random (+1.23), and Gradient × Input beats it slightly (+0.25). This is expected for methods that explain whatever function the network computes, trained or not; E1 shows that their rankings change completely.
- **E3:** Masking the patches that the random model attends to hurts the trained model only slightly more than masking random patches (+0.24, against +1.69 for its own attention).

So the effect of attention comes from learned weights, rather than from simple image statistics such as brightness or edges.

![Sanity check E3: patches chosen by the trained model's own attention, by the attention of the randomly initialised model, and at random, all masked in the trained model (test set).](../../figures/crossmodel_pretrained_test.png){width=4.6in}

# 4. Conclusions and Future Work

On DeiT-Small, the last-layer [CLS] attention is a useful but misleading guide to what the model relies on. As a ranking over many patches, it is the strongest of all the tested methods. However, its very top consists of background "register" tokens whose pixels hardly matter, and its weights can be shuffled with little effect on the output. The attention of the middle blocks is more faithful than that of the last block. To find a single most important region, single-patch occlusion is much more reliable than either attention or gradients. Attention should therefore be read as correlated with importance, rather than as the reason for a prediction, and the layer it is taken from matters.

**Limitations.**

- Only one model and one dataset were tested.
- Masking patches with a flat colour creates images unlike the training data, and the model is not retrained on masked images as in the ROAR benchmark (Hooker et al., 2019). Part of every drop may come from this shift, so the results describe sensitivity to this particular intervention.
- The linear layer is trained on a frozen encoder, so the attention is the same for every class, while the gradients depend on the class.
- The factor of two for high-norm tokens is an arbitrary cut.
- The shuffling test changes one block at a time.

**Future work.**

- Repeat the tests on a model trained with explicit register tokens (Darcet et al., 2024). If the register explanation is right, the weak start should disappear there.
- Shuffle the attention of all blocks at once, and study single heads rather than the head average.
- Use other datasets and other ways of masking, such as blurring.

# References

Abnar, S., & Zuidema, W. (2020). Quantifying attention flow in transformers. *ACL*.

Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M., & Kim, B. (2018). Sanity checks for saliency maps. *NeurIPS*.

Darcet, T., Oquab, M., Mairal, J., & Bojanowski, P. (2024). Vision transformers need registers. *ICLR*.

Hooker, S., Erhan, D., Kindermans, P.-J., & Kim, B. (2019). A benchmark for interpretability methods in deep neural networks. *NeurIPS*.

Jain, S., & Wallace, B. C. (2019). Attention is not explanation. *NAACL*.

Kindermans, P.-J., Hooker, S., Adebayo, J., Alber, M., Schütt, K. T., Dähne, S., Erhan, D., & Kim, B. (2019). The (un)reliability of saliency methods. In *Explainable AI: Interpreting, Explaining and Visualizing Deep Learning*. Springer.

Parkhi, O. M., Vedaldi, A., Zisserman, A., & Jawahar, C. V. (2012). Cats and dogs. *CVPR*.

Petsiuk, V., Das, A., & Saenko, K. (2018). RISE: Randomized input sampling for explanation of black-box models. *BMVC*.

Samek, W., Binder, A., Montavon, G., Lapuschkin, S., & Müller, K.-R. (2017). Evaluating the visualization of what a deep neural network has learned. *IEEE Transactions on Neural Networks and Learning Systems*.

Simonyan, K., Vedaldi, A., & Zisserman, A. (2014). Deep inside convolutional networks: Visualising image classification models and saliency maps. *ICLR Workshop*.

Smilkov, D., Thorat, N., Kim, B., Viégas, F., & Wattenberg, M. (2017). SmoothGrad: Removing noise by adding noise. *arXiv:1706.03825*.

Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic attribution for deep networks. *ICML*.

Touvron, H., Cord, M., Douze, M., Massa, F., Sablayrolles, A., & Jégou, H. (2021). Training data-efficient image transformers & distillation through attention. *ICML*.

Wiegreffe, S., & Pinter, Y. (2019). Attention is not not explanation. *EMNLP*.

Zeiler, M. D., & Fergus, R. (2014). Visualizing and understanding convolutional networks. *ECCV*.
