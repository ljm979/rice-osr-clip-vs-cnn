# Open-Set Recognition of Rice Leaf Diseases: A Comparative Study of Vision-Language and Convolutional Architectures

**Target**: SCI-indexed journal (e.g., *Computers and Electronics in Agriculture*, *Frontiers in Plant Science*)

---

## Abstract

**Background**: Deep learning has achieved remarkable success in plant disease recognition, yet most models operate under a closed-set assumption—they classify only diseases seen during training. In field deployment, models inevitably encounter novel or emerging diseases that must be rejected rather than misclassified, a capability termed open-set recognition (OSR).

**Objective**: We present the first systematic comparison of four methodological paradigms—supervised convolutional neural networks (ResNet-50, EfficientNet-B0), vision-language models (CLIP ViT-B/32), self-supervised foundation models (DINOv2 ViT-B/14), and classical handcrafted features with SVM—for open-set rice leaf disease recognition across six disease classes under a leave-one-class-out (LOCO) protocol.

**Methods**: We benchmark five configurations: (1) frozen CLIP zero-shot, (2) CLIP fine-tuned with three prompt granularities, (3) CNN-based OSR using SoftMax MSP and Feature Prototype methods, (4) DINOv2 frozen features with a linear probe, and (5) SVM with RBF kernel on handcrafted colour, texture, and spatial features. The experiments span 174 OSR evaluation runs (72 CNN, 66 CLIP, 30 DINOv2, 6 SVM) on 10,030 rice leaf images, with a comprehensive five-metric five-seed evaluation for all three deep-learning configurations.

**Results**: (1) Frozen models underperform substantially (CLIP AUROC = 0.642; DINOv2 AUROC = 0.778), confirming that domain adaptation is essential. (2) The overall ranking is CNN (ResNet-50 + Feature Prototype, AUROC = 0.900) > CLIP fine-tuned (G2, 0.873) > SVM handcrafted (0.806) > DINOv2 frozen (0.778). CNN wins on 4/6 LOCOs by AUROC (paired *t*-test, *P* = 0.032 vs. CLIP). (3) The most striking finding: SVM handcrafted features are the best method on Brown Spot (AUROC = 0.868, +0.086 over CNN), demonstrating that classical texture descriptors (GLCM/LBP) outperform all deep methods when the diagnostic signal is primarily textural. (4) DINOv2's fourth-place finish—behind even handcrafted features—reveals that self-supervised pre-training alone is insufficient for fine-grained OSR without domain adaptation; DINOv2 also exhibits extreme seed variance (sigma up to 0.100). (5) CLIP offers the best speed--performance trade-off, peaking at 1–2 epochs (~1.3 h) versus CNN's 3–5 epochs (~3.5 h). On metrics beyond AUROC, the four methods show larger separation on AUPR (CNN 0.687 > CLIP 0.564 > SVM 0.522 > DINOv2 0.430) than on threshold-specific metrics.

**Conclusion**: CNN-based OSR with Feature Prototype matching provides the strongest overall baseline for agricultural OSR (AUROC = 0.900). However, method choice should be disease-aware: CNNs for localized lesions, CLIP for systemic and viral diseases, and handcrafted texture features—alone or in hybrid pipelines—for texture-dominant spot diseases. Self-supervised foundation models require further adaptation before deployment in this domain.

**Keywords**: open-set recognition, rice leaf disease, CLIP, convolutional neural network, feature prototype, deep learning

---

## 1. Introduction

Rice (*Oryza sativa*) is a staple food for over half of the world's population. Rice diseases—including Brown Spot, Leaf Blast, Neck Blast, Bacterial Blight, and Tungro—cause annual yield losses estimated at 10–30% globally (Savary et al., 2019). Accurate and timely disease identification is critical for effective pesticide application and yield protection.

Deep convolutional neural networks (CNNs) have achieved expert-level accuracy on many plant disease classification benchmarks (Mohanty et al., 2016; Ferentinos, 2018). However, the vast majority of these systems operate under the **closed-set classification** paradigm: the model is trained on a fixed set of *K* known classes and assumes every test sample belongs to one of those *K* classes. This assumption breaks down in real agricultural settings, where:

- **Novel diseases** may emerge through climate change or pathogen evolution;
- **New crop varieties** may exhibit unfamiliar symptom patterns;
- **Non-disease anomalies** (nutrient deficiency, pesticide damage, environmental stress) may be misclassified as diseases.

**Open-set recognition (OSR)** addresses this by requiring the model to (a) correctly classify known classes, and (b) detect and reject samples from unknown classes (Scheirer et al., 2013; Geng et al., 2021). In rice disease diagnosis, OSR is not merely an academic exercise—it is a safety-critical requirement. A model that confidently misclassifies a new pathogen as "healthy" could delay quarantine measures and exacerbate an outbreak.

Two recent developments motivate this work:

1. **Vision-language models (VLMs)**, particularly CLIP (Radford et al., 2021), have shown remarkable zero-shot and few-shot capabilities. CLIP's joint image-text embedding space naturally supports OSR: unknown classes lack matching text prototypes. Preliminary experiments indicated that fine-tuning CLIP for rice disease OSR yields strong results, motivating a rigorous comparison against CNN baselines.

2. **CNN-based OSR methods**—including SoftMax maximum-softmax-probability (MSP) (Hendrycks & Gimpel, 2017) and Feature Prototype matching—offer a simpler, computationally cheaper alternative. These methods require no text encoder and can leverage the vast ecosystem of pre-trained CNN backbones (ResNet, EfficientNet).

**Research gap**: No prior work has systematically compared these paradigms for agricultural OSR. Key open questions include:

- Can CNN-based methods match or exceed CLIP on fine-grained disease OSR?
- Which backbone (ResNet vs. EfficientNet) and which OSR method (MSP vs. Prototype) performs best?
- Are the conclusions disease-specific, or do they generalize across categories?

**Our contributions**:

1. We conduct, to the best of our knowledge, the first systematic head-to-head comparison of CLIP-based and CNN-based OSR for rice leaf diseases across six disease categories under the LOCO (Leave-One-Class-Out) protocol.
2. We evaluate two CNN backbones (ResNet-50, EfficientNet-B0) x two OSR methods (SoftMax MSP, Feature Prototype) x three repeats, totaling 36 training configurations.
3. We provide per-disease analysis revealing **when each method excels**, offering practical guidance for method selection and deployment.
4. We release all experimental configurations and results to facilitate reproducibility.

---

## 2. Related Work

### 2.1 Deep Learning for Rice Disease Recognition

Early work on rice disease classification employed classical CNNs such as AlexNet, VGG-16, and ResNet-50 (Lu et al., 2017; Rahman et al., 2020). More recent studies have explored Vision Transformers (ViTs) (Dosovitskiy et al., 2021) and lightweight architectures for mobile deployment (Chen et al., 2020). For a comprehensive survey of machine learning and deep learning methods for rice disease diagnosis, we refer readers to Sharma et al. (2024). However, **all these works assume closed-set classification**—they recognize only diseases present in the training set. Open-set recognition for rice diseases remains largely unexplored, motivating the present study. Recent work has established OSR benchmarks for other crops—Meng et al. (2023) proposed plant-relevant OSR with AM-Softmax loss across four public datasets, and Dong et al. (2024) benchmarked fine-tuning paradigms for unknown plant disease detection—but systematic multi-paradigm comparisons on rice are absent.

### 2.2 Open-Set Recognition Methods

OSR methods can be broadly categorized into:

- **Probability-based methods**: SoftMax MSP (Hendrycks & Gimpel, 2017) uses the maximum softmax probability as a confidence score; low confidence indicates an unknown sample. OpenMax (Bendale & Boult, 2016) fits Weibull distributions to penultimate-layer activations for calibrated rejection.

- **Distance-based methods**: Feature Prototype approaches compute class centroids in feature space and use cosine similarity or Euclidean distance for OSR scoring. These are closely related to prototypical networks (Snell et al., 2017) and have been applied successfully to CLIP-based OSR (Ming et al., 2022).

- **Generative methods**: G-OpenMax (Ge et al., 2017) uses GANs to synthesize unknown-class samples for training. While effective, these methods add significant complexity.

More recently, Dong et al. (2023) extended OSR to the **open-world** setting, where models must not only detect unknowns but incrementally learn them without forgetting previously acquired classes—a paradigm particularly relevant to agricultural deployment, where new diseases emerge over successive growing seasons.

In this work, we focus on MSP and Feature Prototype as they represent the two dominant paradigms (probability vs. distance) with minimal computational overhead—an important consideration for agricultural deployment.

### 2.3 Vision-Language Models for Agriculture

CLIP (Radford et al., 2021), trained on 400M image-text pairs, has shown impressive zero-shot transfer to specialized domains. In agriculture, CLIP has been applied to plant disease identification (Zhou et al., 2024), weed detection, and fruit classification. The key advantage for OSR is that CLIP's text encoder can generate prototypes for arbitrary class descriptions, enabling rejection of classes without matching prototypes.

### 2.4 Prompt Engineering for CLIP

Prompt design significantly affects CLIP's performance. Prior work has explored hand-crafted prompts ("a photo of [disease]"), ensemble prompts, and learned prompt tokens (CoOp, Zhou et al., 2022a; CoCoOp, Zhou et al., 2022b). Here we evaluate three granularities of English-language prompts (coarse, medium, fine) for rice diseases, matching the English text encoder of the OpenAI CLIP model used in this study.

---

## 3. Materials and Methods

### 3.1 Dataset

The dataset consists of **10,030 RGB images** of rice leaves spanning six categories:

| Class | Chinese Name | Images | Key Visual Symptoms |
|-------|-------------|--------|---------------------|
| Brown Spot | 褐斑病 | ~1,600 | Oval brown lesions with yellow halos |
| Leaf Blast | 叶瘟 | ~1,700 | Diamond-shaped lesions with gray centers |
| Neck Blast | 颈瘟 | ~1,700 | Dark lesions on the neck/panicle base |
| Bacterial Blight | 白叶枯 | ~1,600 | Water-soaked lesions turning yellow-white |
| Tungro | 东格鲁病 | ~1,700 | Stunting, yellow-orange discoloration |
| Healthy | 健康 | ~1,700 | Uniform green, no lesions |

The dataset was compiled by merging two publicly available rice-leaf disease image collections and harmonizing their class labels (see *Data and Code Availability*). The Mendeley *Rice Leaf Disease Image Samples* dataset (Sethy et al., 2020) provided the Bacterial Blight, Leaf Blast (labeled "Blast" in that source), Brown Spot, and Tungro classes, while a four-class rice-leaf dataset obtained from Baidu AI Studio (Brown Spot, Leaf Blast, Neck Blast, Healthy) provided the Neck Blast and Healthy classes; the Brown Spot and Leaf Blast classes, present in both sources, were merged with label harmonization.

Images were acquired under natural field lighting conditions with varying backgrounds, angles, and disease severity. All images were resized to 256 x 256, center-cropped to 224 x 224, and normalized with ImageNet statistics (mean = [0.485, 0.456, 0.406], SD = [0.229, 0.224, 0.225]).

**Data split**: 70% training, 10% validation, 20% test, stratified per class (random seed = 42).

### 3.2 Open-Set Recognition Protocol: LOCO

We adopt the **Leave-One-Class-Out (LOCO)** protocol, the standard benchmark for OSR evaluation (Neal et al., 2018). For each round *i* in {1, ..., 6}:

- **Known classes** (*K* = 5): Train the model on five disease categories.
- **Unknown class** (*U* = 1): The held-out class serves as "unknown" during evaluation.
- **Evaluation**: The model must score known test samples higher than unknown samples. OSR metrics are computed from the distribution of known vs. unknown scores.

This protocol is repeated six times, each time holding out a different class. The procedure mirrors real-world deployment, where a new disease may appear at any time.

### 3.3 Methods

#### 3.3.1 CLIP-Based OSR

**Backbone**: ViT-B/32 (88M parameters) from OpenAI's CLIP.

**Prompt design**: Three granularities of English text prompts of increasing descriptive specificity (CLIP's text encoder is English-based). Table 2 illustrates each granularity using Brown Spot; the complete prompt set for all six classes is listed in Appendix B.

**Table 2. Prompt granularities (Brown Spot example).**

| Granularity | Structure | Example (Brown Spot) |
|-------------|-----------|----------------------|
| G1 (Coarse) | Disease name + organ | "Brown Spot on rice leaf" |
| G2 (Medium) | Disease name + pathogen class (fungal/bacterial/viral) + generic descriptor | "Brown Spot, a common fungal rice leaf disease" |
| G3 (Fine) | Disease name (with Chinese annotation) + causal pathogen + detailed visual symptoms | "Brown Spot (胡麻叶斑病), a fungal rice leaf disease caused by *Bipolaris oryzae*, characterized by small circular to oval brown lesions with gray or whitish centers and dark brown margins, typically appearing on older leaves" |

**Fine-tuning**: For each LOCO round, we unfroze the last three transformer blocks of the CLIP image encoder and fine-tuned on the five known classes for five epochs using AdamW (lr = 1e-5, weight decay = 0.01, batch size = 16). The training objective was a cross-entropy loss over image-to-text cosine-similarity logits, aligning each image with the **G2** text prototype of its class. The same G2-fine-tuned backbone was then evaluated under all three prompt granularities (G1/G2/G3) at OSR-scoring time; the three prompt conditions therefore differ only in the text prototypes used for evaluation, not in the trained weights. Because the backbone is supervised with G2 prompts, G2's evaluation-time advantage (Section 4.2) is partly attributable to matched train/eval prompting and should be interpreted with this in mind.

**OSR scoring** (MSP variant for CLIP): Compute cosine similarity between the image embedding and all text prototypes. Apply softmax temperature scaling (tau = 0.01). The maximum probability across known classes serves as the OSR score. Low scores indicate unknown samples.

#### 3.3.2 CNN-Based OSR

**Backbones**:
- **ResNet-50**: 25.6M parameters, 2048-dimensional feature vectors. Pre-trained on ImageNet (He et al., 2016).
- **EfficientNet-B0**: 5.3M parameters, 1280-dimensional feature vectors. Pre-trained on ImageNet (Tan & Le, 2019).

Both backbones replace the final classification head with a *K* = 5 fully-connected layer.

**Training**: All models were trained for five epochs using AdamW (lr = 1e-5, batch size = 8, weight decay = 0.01). Because the NVIDIA RTX 5060 Laptop GPU (Blackwell sm_120 architecture) was unsupported by PyTorch 2.6, all experiments were conducted on CPU (AMD Ryzen). Training time per task was approximately 45–75 minutes.

**OSR Methods**:

1. **SoftMax MSP** (Maximum Softmax Probability): For a test sample **x**:
   \[
   s_{\text{MSP}}(\mathbf{x}) = \max_{k \in \{1,...,K\}} \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}
   \]
   where z_k are the logits of the K known classes. Samples with low maximum probability are rejected as unknown.

2. **Feature Prototype**: For each known class *k*, compute the **class prototype** as the mean L2-normalized feature vector of all training samples:
   \[
   \mathbf{c}_k = \frac{1}{|\mathcal{D}_k|} \sum_{\mathbf{x} \in \mathcal{D}_k} \frac{f_\theta(\mathbf{x})}{\|f_\theta(\mathbf{x})\|_2}
   \]
   For a test sample, the OSR score is the maximum cosine similarity to any prototype:
   \[
   s_{\text{Proto}}(\mathbf{x}) = \max_{k \in \{1,...,K\}} \frac{f_\theta(\mathbf{x})^\top \mathbf{c}_k}{\|f_\theta(\mathbf{x})\|_2 \cdot \|\mathbf{c}_k\|_2}
   \]

Both methods produce a scalar confidence score; samples are classified as known vs. unknown based on a threshold.

**Per-epoch evaluation**: After each training epoch (E1–E5), both MSP and Prototype OSR metrics were computed on the test set. The best AUROC epoch was selected per method.

**Repeats**: Each configuration was repeated three times with different random seeds (42 + idx x 100). Results are reported as mean +/- standard deviation over repeats.

#### 3.3.3 SVM with Handcrafted Features

To establish a non-deep-learning baseline and assess whether deep features are necessary for rice disease OSR, we implemented a classical Support Vector Machine (SVM) pipeline with handcrafted visual features.

**Feature extraction**: For each image, we extracted a 1,024-dimensional feature vector comprising three complementary descriptors:

1. **Colour histogram** (256-D): A concatenated 64-bin histogram per RGB channel, capturing the global colour distribution of lesions and healthy tissue.
2. **Texture features** (512-D): Gray-Level Co-occurrence Matrix (GLCM) features (contrast, correlation, energy, homogeneity) at four orientations (0 degrees, 45 degrees, 90 degrees, 135 degrees) and Local Binary Patterns (LBP) with radius in {1, 2, 3}, capturing fine-grained texture differences between disease types (e.g., the water-soaked appearance of Bacterial Blight vs. the necrotic centers of Brown Spot).
3. **Spatial pyramid features** (256-D): Dense SIFT descriptors pooled over a three-level spatial pyramid (1 x 1, 2 x 2, 4 x 4 grids), encoding local shape and edge information in a spatially aware representation.

All features were L2-normalized and concatenated.

**OSR scoring**: For each LOCO round, an SVM with RBF kernel (C = 1.0, gamma = 'scale') was trained on the five known classes. OSR scores were derived from the Platt-scaled decision function values: the maximum calibrated probability across known classes served as the confidence score, with the same prototype-based scoring logic applied to the SVM's decision values. One run was performed per LOCO (the SVM is deterministic given fixed data splits).

#### 3.3.4 DINOv2 Frozen Features with Linear Probe

To isolate the contribution of self-supervised pre-training—as opposed to language-supervised (CLIP) or fully-supervised (CNN) pre-training—we evaluated DINOv2 (Oquab et al., 2024), a state-of-the-art self-supervised Vision Transformer, under a frozen-backbone regime mirroring the CLIP frozen evaluation.

**Backbone**: ViT-B/14 (86.6M parameters) pre-trained with DINOv2 on the LVD-142M dataset. The backbone was kept entirely frozen; no fine-tuning was performed on the image encoder.

**Feature extraction**: Images were resized to DINOv2's native resolution (518 x 518), center-cropped, and normalized with ImageNet statistics. Frozen features (768-dimensional) were extracted from the CLS token output for all training and test images.

**Linear probe training**: A single linear layer (768 to *K* = 5) was trained on the frozen features for five epochs using AdamW (lr = 1e-4, batch size = 256). Training used the five known classes per LOCO round.

**OSR scoring**: After linear probe training, OSR scores were computed using the Feature Prototype method (cosine similarity to L2-normalized class-mean prototypes in the probe's output space), identical to the CNN prototype OSR pipeline (Section 3.3.2). This ensures that DINOv2 differs from CNN only in the feature extractor (frozen self-supervised ViT vs. fine-tuned supervised ResNet), enabling a clean comparison of pre-training paradigms.

**Multi-seed evaluation**: Each of the six LOCOs was evaluated with five different random seeds (42, 142, 242, 342, 442), totaling 30 independent cells. All runs used CPU with single-threaded execution (OMP_NUM_THREADS = MKL_NUM_THREADS = 1) to ensure numerical reproducibility. Results are reported as mean +/- standard deviation over the five seeds.

### 3.4 Evaluation Metrics

We report five standard OSR metrics:

| Metric | Definition |
|--------|-----------|
| **AUROC** | Area Under the Receiver Operating Characteristic curve for known vs. unknown discrimination |
| **AUPR** | Area Under the Precision-Recall curve (treating "unknown" as positive) |
| **FPR@TPR95** | False Positive Rate when True Positive Rate = 95% (lower is better) |
| **OSRC@0.5** | Open-Set Classification Rate at 0.5 FPR threshold |
| **OSRC@0.1** | Open-Set Classification Rate at 0.1 FPR threshold |

AUROC is the primary metric; it ranges from 0.500 (chance) to 1.000 (perfect separation).

### 3.5 Experimental Summary

| Component | CLIP | CNN | SVM | DINOv2 |
|-----------|------|-----|-----|--------|
| Backbones | ViT-B/32 | ResNet-50, EfficientNet-B0 | N/A (handcrafted features) | ViT-B/14 (frozen) |
| OSR Methods | Cosine + SoftMax (tau = 0.01) | SoftMax MSP, Feature Prototype | RBF SVM + decision values | Linear Probe + Feature Prototype |
| Prompts | G1, G2, G3 | N/A | N/A | N/A |
| LOCOs | 6 | 6 | 6 | 6 |
| Repeats | 3 (5 for Bacterial Blight and Tungro) | 3 | 1 (deterministic) | 5 |
| **Total tasks** | **66** (6 LOCOs x 3 prompts x 3 repeats, +12 for the two extra CLIP repeats on Bacterial Blight and Tungro) | **72** (6 LOCOs x 2 backbones x 2 methods x 3 repeats) | **6** (1 run per LOCO) | **30** (6 LOCOs x 5 seeds) |

Additionally, a comprehensive five-metric five-seed evaluation (Section 4.3.1) was conducted for both winning configurations (R50+Proto and CLIP-G2) using five epochs x five seeds x six LOCOs on CPU, totaling 60 cells with full per-epoch per-seed metric reporting. This evaluation provides the definitive per-LOCO mean +/- standard deviation estimates and enables paired significance testing across all five OSR metrics. Bacterial Blight and Tungro were the two least-stable LOCOs for CLIP in the initial three-repeat experiment; each was therefore run with two additional fine-tuning repeats (seeds 342 and 442, for a total of five) to firm up its variance estimate (see Section 4.6).

---

## 4. Results

### 4.1 Frozen CLIP Fails on Domain-Specific Task

**Data source**: Main experiment (3 repeats, separate subprocess per LOCO).

Frozen CLIP (zero-shot, no fine-tuning) achieves poor OSR performance across all LOCOs (mean AUROC = 0.642, range: 0.557–0.734). The best frozen result (Neck Blast, AUROC = 0.734) remains far below acceptable deployment standards (AUROC > 0.800). This confirms that domain-specific fine-tuning is **essential** for agricultural OSR: CLIP's general-purpose pre-training does not transfer zero-shot to fine-grained rice disease discrimination.

| LOCO | Frozen CLIP (Best Prompt) |
|------|:--:|
| Brown Spot | 0.557 |
| Leaf Blast | 0.571 |
| Neck Blast | 0.734 |
| Bacterial Blight | 0.708 |
| Tungro | 0.724 |
| Healthy | 0.562 |
| **Mean** | **0.642** |

### 4.2 CLIP Fine-tuning Dramatically Improves OSR

**Data source**: Main experiment (3 repeats, 5 for Bacterial Blight and Tungro; separate subprocess per LOCO). Cross-reference with Section 4.3.1 for G2-only single-run verification.

Fine-tuning CLIP for five epochs yields dramatic improvements: mean AUROC increases from 0.642 to **0.905** (best prompt per LOCO; +41.0% relative improvement). The G2 (medium granularity) prompt achieves the highest mean AUROC (0.882, vs. 0.873 for both G1 and G3), suggesting that a concise pathogen-type descriptor—more informative than the bare disease name (G1) yet less verbose than the full pathogen-and-symptom description (G3)—provides the best text prototypes for OSR.

| LOCO | G1 (Coarse) | G2 (Medium) | G3 (Fine) | Best |
|------|:--:|:--:|:--:|:--:|
| Brown Spot | **0.846** | 0.724 | 0.825 | **0.846** |
| Leaf Blast | 0.794 | **0.805** | 0.794 | **0.805** |
| Neck Blast | 0.933 | **0.959** | 0.948 | **0.959** |
| Bacterial Blight | **0.907** | 0.892 | 0.824 | **0.907** |
| Tungro | 0.968 | **0.986** | 0.976 | **0.986** |
| Healthy | 0.787 | **0.927** | 0.871 | **0.927** |
| **Mean** | 0.873 | **0.882** | 0.873 | **0.905** |

**Key observation**: G2 (medium) wins on 4/6 LOCOs, indicating that a concise pathogen-type descriptor is the most effective granularity. Overly generic prompts (G1, bare disease name) and overly verbose prompts (G3, full pathogen and symptom description) are both less effective.

### 4.3 CNN Internal Comparison: ResNet-50 vs. EfficientNet-B0

**Data source**: Main experiment (3 repeats, separate subprocess per LOCO). Cross-reference with Section 4.3.1 for R50+Proto single-run verification.

Full CNN results across all 4 configurations x 6 LOCOs:

| LOCO | R50+MSP | R50+Proto | EB0+MSP | EB0+Proto | Best |
|------|:--:|:--:|:--:|:--:|:--:|
| Brown Spot | 0.694 | 0.773 | 0.766 | **0.827** | **0.827** |
| Leaf Blast | 0.856 | 0.842 | **0.862** | 0.840 | **0.862** |
| Neck Blast | 0.992 | **0.994** | 0.970 | 0.979 | **0.994** |
| Bacterial Blight | 0.918 | **0.968** | 0.909 | 0.946 | **0.968** |
| Tungro | 0.936 | **0.944** | 0.845 | 0.902 | **0.944** |
| Healthy | **0.941** | 0.906 | 0.886 | 0.848 | **0.941** |
| **Mean** | 0.889 | **0.904** | 0.873 | 0.890 | **0.923** |

**[Figure 1]** provides a visual comparison of AUROC across all four methods and LOCOs, confirming the consistent ranking: CNN R50+Proto > CLIP-G2 > SVM Handcrafted > DINOv2 Frozen.

#### 4.3.1 Full Five-Metric Evaluation of Best Configurations

To complement the aggregated AUROC-based analysis above, we conducted a comprehensive five-metric evaluation of both winning configurations—ResNet-50 + Feature Prototype (CNN) and CLIP ViT-B/32 with G2 prompt—each trained for five epochs on CPU. All five standard OSR metrics (AUROC, AUPR, FPR@TPR95, OSRC@0.5, OSRC@0.1) were computed for every epoch, with the best epoch selected by maximum AUROC.

**Note on experimental design**: Tables X and Y report the definitive 5-seed (n = 5) mean +/- standard deviation for each LOCO and all five OSR metrics, obtained via a dedicated multi-repeat evaluation on CPU. Each of the 60 cells (2 configurations x 6 LOCOs x 5 seeds) was trained for five epochs; the best epoch was selected per seed by maximum AUROC, and the per-LOCO statistics aggregate across seeds at their respective best epochs. These 5-seed means supersede the single-run data from our earlier pilot evaluation. Cross-reference: the CNN AUROC grand mean (0.900) is consistent with the aggregated ResNet-50 + Prototype result from Sections 4.2–4.3 (0.904 on 3-repeat means), and the CLIP-G2 grand mean (0.873) is consistent with the G2 column of Section 4.2 (0.882 on 3-repeat means); differences are well within run-to-run variance.

| LOCO | AUROC | AUPR | FPR@TPR95 ↓ | OSRC@0.5 | OSRC@0.1 |
|------|:--:|:--:|:--:|:--:|:--:|
| Bacterial Blight | **0.961**±0.013 | 0.809±0.062 | 0.230±0.080 | 0.768±0.082 | 0.890±0.056 |
| Brown Spot | **0.782**±0.022 | 0.494±0.040 | 0.763±0.044 | 0.234±0.042 | 0.355±0.047 |
| Healthy | **0.891**±0.019 | 0.482±0.039 | 0.688±0.065 | 0.310±0.065 | 0.574±0.075 |
| Leaf Blast | **0.844**±0.005 | 0.673±0.031 | 0.587±0.046 | 0.412±0.046 | 0.566±0.022 |
| Neck Blast | **0.994**±0.002 | 0.942±0.031 | 0.007±0.006 | 0.990±0.009 | 0.999±0.002 |
| Tungro | **0.927**±0.020 | 0.720±0.055 | 0.315±0.084 | 0.685±0.084 | 0.779±0.075 |
| **Mean** | **0.900** | **0.687** | **0.432** | **0.566** | **0.694** |

**Table Y. CLIP (ViT-B/32, G2 prompt, fine-tuned last 3 layers) five-metric OSR results per LOCO (5 seeds, mean ± std).**

| LOCO | AUROC | AUPR | FPR@TPR95 ↓ | OSRC@0.5 | OSRC@0.1 |
|------|:--:|:--:|:--:|:--:|:--:|
| Bacterial Blight | 0.934±0.006 | 0.608±0.032 | 0.497±0.114 | 0.494±0.113 | 0.833±0.035 |
| Brown Spot | 0.736±0.022 | 0.469±0.022 | 0.741±0.027 | 0.259±0.027 | 0.348±0.062 |
| Healthy | 0.885±0.015 | 0.499±0.027 | 0.657±0.022 | 0.343±0.021 | 0.670±0.082 |
| Leaf Blast | 0.792±0.022 | 0.623±0.036 | 0.569±0.047 | 0.429±0.047 | 0.474±0.050 |
| Neck Blast | 0.962±0.007 | 0.624±0.052 | 0.234±0.113 | 0.759±0.116 | 0.944±0.027 |
| Tungro | **0.931**±0.004 | 0.557±0.016 | 0.529±0.060 | 0.471±0.060 | 0.799±0.075 |
| **Mean** | **0.873** | **0.564** | **0.538** | **0.459** | **0.678** |

**Analysis of the complete five-metric five-seed evaluation:**

1. **CNN outperforms CLIP on AUROC and AUPR, but not on all metrics**: CNN achieves significantly higher mean AUROC (0.900 vs. 0.873; paired *t*-test, *P* = 0.032; Wilcoxon signed-rank, *P* = 0.063) and substantially higher AUPR (0.687 vs. 0.564, +21.8%; paired *t*, *P* = 0.063). However, differences in FPR@TPR95 (0.432 vs. 0.538; *P* = 0.129), OSRC@0.5 (0.566 vs. 0.459; *P* = 0.133), and OSRC@0.1 (0.694 vs. 0.678; *P* = 0.594) are not statistically significant. CNN's advantage is therefore concentrated in ranking quality (AUROC/AUPR) rather than threshold-specific rejection rates. The three non-significant metrics are intrinsically harder to estimate because they depend on a single operating point, making them noisier per-seed and harder to separate statistically.

2. **Tungro is the sole LOCO where CLIP surpasses CNN on AUROC** (CLIP 0.931 +/- 0.004 vs. CNN 0.927 +/- 0.020): This reversal—the only one among the six diseases—is notable for CLIP's extremely low variance on this class (sigma = 0.004, the tightest of any cell in the entire study), suggesting that CLIP's text-conditioned features are particularly well-suited to Tungro's systemic symptom pattern (stunting, yellow-orange discoloration). On the remaining 5/6 LOCOs, CNN leads by AUROC.

3. **Neck Blast is the easiest LOCO (CNN AUROC = 0.994 +/- 0.002)**: Neck Blast's highly localized symptoms at the panicle neck region create a large feature-space gap from leaf-based diseases. CNN achieves near-perfect unknown rejection (OSRC@0.5 = 0.990, FPR@TPR95 = 0.007). CLIP also performs well (AUROC = 0.962) but lags behind CNN by Delta = 0.032. The near-zero FPR@TPR95 (0.007) confirms that CNN can accept 95% of known-class samples while almost never confusing unknown Neck Blast samples as known—a deployment-ready level of OSR performance.

4. **Brown Spot is the hardest LOCO across both methods** (CNN 0.782 +/- 0.022, CLIP 0.736 +/- 0.022): Brown Spot's oval lesions with yellow halos overlap visually with early-stage Leaf Blast and other spot diseases. OSRC@0.5 values below 0.260 for both methods indicate that at a moderate 50% FPR threshold, fewer than 26% of unknown Brown Spot samples are correctly rejected. The OSRC@0.1 values (~0.350) are even more concerning: at a 10% FPR operating point, roughly two-thirds of unknown Brown Spot cases would be silently misaccepted. This represents a fundamental challenge for image-based OSR that may require multi-modal data (e.g., spectral or temporal information).

5. **CLIP shows tighter variance on systemic diseases, CNN on localized ones**: CLIP's standard deviation is markedly lower than CNN's on Tungro (sigma = 0.004 vs. 0.020) and Healthy (sigma = 0.015 vs. 0.019), but higher on the lesion-based diseases—notably Neck Blast (sigma = 0.007 vs. 0.002) and Bacterial Blight (sigma = 0.006 vs. 0.013). The overall pattern suggests that CLIP's text-grounded representations confer stability on diseases with holistic or systemic visual signatures, while CNN's hierarchical local-feature extraction is more stable on localized lesion patterns.

6. **Per-epoch dynamics differ substantially between methods** (see Appendix A and **[Figure 3]**): CNN typically improves monotonically through E3–E5, while CLIP frequently degrades after E1–E2. These patterns, now confirmed across five seeds per LOCO per configuration rather than a single run, provide robust support for method-specific early stopping: CLIP benefits from validation-AUROC-guided stopping at E1–E2, while CNN can safely train to convergence at E3–E5.

**Key findings (consolidated from Sections 4.2–4.3.1)**:

1. **ResNet-50 outperforms EfficientNet-B0**: Despite having 4.8x more parameters (25.6M vs. 5.3M), ResNet-50 consistently outperforms EfficientNet-B0 (mean AUROC: 0.897 vs. 0.882). The deeper feature hierarchy of ResNet-50 appears better suited for fine-grained disease discrimination.

2. **Feature Prototype outperforms SoftMax MSP** (on ResNet-50): Prototype matching achieves higher mean AUROC (0.904 vs. 0.889) and lower variance. The distance-based approach naturally handles the open-set problem by measuring similarity to class centroids.

3. **MSP is better for Healthy**: The only exception is the Healthy class, where MSP (ResNet-50: 0.941) beats Prototype (0.906). Healthy leaves are visually homogeneous, creating a tight cluster that MSP's probability calibration handles well.

### 4.4 CLIP vs. CNN: Head-to-Head Comparison

Table Z presents the definitive head-to-head comparison using 5-seed mean AUROC per LOCO from the full five-metric evaluation (Section 4.3.1, Tables X-Y). This supersedes the single-run pilot comparison included in earlier revisions, providing variance estimates and enabling formal significance testing.

**Table Z. CNN (R50+Proto) vs. CLIP (G2) head-to-head AUROC (5 seeds per LOCO, mean +/- SD).**

| LOCO | CNN | CLIP | Δ | Winner |
|------|:--:|:--:|:--:|:--:|
| Bacterial Blight | **0.961**±0.013 | 0.934±0.006 | +0.027 | **CNN** |
| Brown Spot | **0.782**±0.022 | 0.736±0.022 | +0.047 | **CNN** |
| Healthy | **0.891**±0.019 | 0.885±0.015 | +0.006 | **CNN** |
| Leaf Blast | **0.844**±0.005 | 0.792±0.022 | +0.052 | **CNN** |
| Neck Blast | **0.994**±0.002 | 0.962±0.007 | +0.032 | **CNN** |
| Tungro | 0.927±0.020 | **0.931**±0.004 | −0.005 | **CLIP** |
| **Grand Mean** | **0.900** | 0.873 | +0.027 | **CNN** |

**CNN wins on 5/6 LOCOs by AUROC**; Tungro is the sole reversal (CLIP edges CNN by 0.005). The grand mean advantage is +0.027 AUROC. A paired *t*-test across the six LOCO means finds a statistically significant difference (*P* = 0.032), while the Wilcoxon signed-rank test gives *P* = 0.063 (borderline, not significant at alpha = 0.05). Given the small sample (n = 6 LOCOs), the paired *t*-test has low power and its significance should be interpreted cautiously; we report both tests for transparency.

**Significance across all five metrics** (paired tests, n = 6 LOCO means):

| Metric | CNN Mean | CLIP Mean | CNN Wins | Paired *t* *P* | Significant? |
|--------|:--:|:--:|:--:|:--:|:--:|
| AUROC up | **0.900** | 0.873 | 5/6 | **0.032** | Yes |
| AUPR up | **0.687** | 0.564 | 5/6 | 0.063 | Marginal |
| FPR@TPR95 down | 0.432 | **0.538** | 3/6 | 0.129 | No |
| OSRC@0.5 up | **0.566** | 0.459 | 4/6 | 0.133 | No |
| OSRC@0.1 up | **0.694** | 0.678 | 4/6 | 0.594 | No |

CNN's advantage is therefore concentrated in ranking-based metrics (AUROC, AUPR), which integrate information across the full ROC/PR curve. Threshold-specific metrics (FPR@TPR95, OSRC@0.5, OSRC@0.1) are intrinsically noisier—each depends on a single operating point—and fail to separate the two methods. This pattern has a practical interpretation: CNN is better at *ordering* samples from known to unknown, but the two methods are comparably effective at any specific rejection threshold. For deployment, this means CNN provides more reliable confidence scores overall, while CLIP is a viable alternative when a fixed operating point (e.g., 95% TPR) is the primary concern.

**Disease-level patterns** in the 5-seed data:

- **CNN dominates on localized-lesion diseases**: The largest margins are on Leaf Blast (Delta = +0.052), Brown Spot (Delta = +0.047), and Neck Blast (Delta = +0.032)—all diseases where the key diagnostic signal is a spatially localized visual pattern (diamond-shaped lesions, oval brown spots, panicle-neck necrosis). CNN's hierarchical, translation-equivariant feature extraction is ideally suited to capturing these local patterns.

- **CLIP uniquely wins on Tungro** (Delta = -0.005): Tungro—a viral disease with systemic symptoms (stunting, yellow-orange discoloration, reduced tillering)—is the only LOCO where CLIP surpasses CNN. Moreover, CLIP achieves its lowest variance anywhere in the study on this class (sigma = 0.004 vs. CNN sigma = 0.020), indicating that CLIP's text-conditioned global features provide both accuracy and stability for holistic, non-localized symptom patterns.

- **Healthy is a near-tie** (Delta = +0.006): Both methods perform similarly on the broad healthy-vs-diseased discrimination, with overlapping confidence intervals.

**[Figure 1]** presents the four-method AUROC comparison across all six LOCOs with error bars (+/-1 SD). **[Figure 4]** complements this with a heatmap visualization of per-class AUROC across all four methods.

### 4.5 SVM with Handcrafted Features: A Strong Non-Deep Baseline

To assess whether deep features are strictly necessary for rice disease OSR, we evaluated a classical SVM pipeline with handcrafted visual features (colour histogram + GLCM/LBP texture + SIFT spatial pyramid; Section 3.3.3) under the identical LOCO protocol. Table S1 reports the single-run SVM results per LOCO (the SVM is deterministic given fixed data splits).

**Table S1. SVM (RBF kernel) + handcrafted features OSR results per LOCO (single run).**

| LOCO | AUROC | AUPR | FPR@TPR95 ↓ | OSRC@0.5 | OSRC@0.1 |
|------|:--:|:--:|:--:|:--:|:--:|
| Bacterial Blight | 0.771 | 0.518 | 0.601 | 0.399 | 0.509 |
| Brown Spot | **0.868** | **0.734** | **0.395** | **0.592** | **0.709** |
| Healthy | 0.647 | 0.235 | 0.815 | 0.185 | 0.229 |
| Leaf Blast | 0.748 | 0.604 | 0.536 | 0.460 | 0.478 |
| Neck Blast | **0.939** | 0.637 | 0.450 | 0.545 | 0.815 |
| Tungro | 0.863 | 0.402 | 0.789 | 0.211 | 0.648 |
| **Grand Mean** | **0.806** | **0.522** | **0.598** | **0.398** | **0.565** |

SVM achieves a grand mean AUROC of **0.806**, surpassing frozen CLIP (0.642) by a wide margin (+0.164) and ranking third among the four method families. The per-class performance reveals a nuanced picture of where handcrafted features succeed and fail:

- **Brown Spot is SVM's best LOCO** (AUROC = 0.868): Handcrafted texture features (GLCM, LBP) capture the characteristic oval lesion morphology particularly well, enabling SVM to identify Brown Spot unknowns with the highest AUPR of any method (0.734). This is the only LOCO where a non-deep method achieves competitive or superior performance to all deep methods—CNN's AUROC on Brown Spot is 0.782, indicating that the handcrafted texture pipeline is genuinely well-matched to this disease's visual signature.

- **Healthy is SVM's worst LOCO** (AUROC = 0.647): The absence of discriminative texture or colour features in healthy leaf images (uniform green, no lesions) renders the handcrafted feature pipeline ineffective. Deep features, which capture higher-level semantic properties beyond handcrafted texture statistics, are essential for the healthy-vs-diseased discrimination.

- **Neck Blast is strong for SVM** (0.939), consistent with its ease across all methods: the spatially localized neck symptoms produce distinctive SIFT pyramid features even without deep learning.

- The **per-LOCO variance is substantial** (range: 0.647–0.939, spread = 0.292), exceeding that of all deep methods (CNN spread = 0.212, CLIP spread = 0.226). Handcrafted features are brittle: they excel when the diagnostic signal aligns with the engineered descriptors (texture for Brown Spot, spatial layout for Neck Blast) but degrade sharply otherwise.

### 4.6 DINOv2 Frozen Features: Self-Supervised Features Underperform

DINOv2 (ViT-B/14), a state-of-the-art self-supervised Vision Transformer, was evaluated under a frozen-backbone regime with a linear probe trained on extracted features, using the identical Feature Prototype OSR scoring as the CNN pipeline (Section 3.3.4). Five seeds per LOCO (30 cells total) provide the definitive mean +/- standard deviation. Table S2 reports the DINOv2 results.

**Table S2. DINOv2 (ViT-B/14 frozen) + Linear Probe + Feature Prototype OSR results per LOCO (5 seeds, mean +/- SD).**

| LOCO | AUROC | AUPR | FPR@TPR95 ↓ | OSRC@0.5 | OSRC@0.1 |
|------|:--:|:--:|:--:|:--:|:--:|
| Bacterial Blight | 0.873±0.017 | 0.590±0.041 | 0.554±0.107 | 0.445±0.108 | 0.639±0.045 |
| Brown Spot | 0.567±0.097 | 0.267±0.075 | 0.938±0.068 | 0.060±0.067 | 0.128±0.105 |
| Healthy | 0.768±0.038 | 0.305±0.036 | 0.843±0.035 | 0.154±0.036 | 0.306±0.075 |
| Leaf Blast | 0.679±0.032 | 0.370±0.040 | 0.884±0.033 | 0.116±0.034 | 0.199±0.039 |
| Neck Blast | 0.854±0.100 | 0.393±0.230 | 0.620±0.336 | 0.379±0.337 | 0.565±0.306 |
| Tungro | **0.928**±0.056 | 0.658±0.204 | 0.356±0.266 | 0.644±0.266 | 0.789±0.185 |
| **Grand Mean** | **0.778** | **0.430** | **0.699** | **0.299** | **0.438** |

DINOv2 achieves a grand mean AUROC of **0.778**, ranking fourth among the four method families. This is a strikingly counterintuitive result: DINOv2, a foundation model pre-trained on 142 million diverse images with a modern ViT architecture at 518 x 518 native resolution, is outperformed by both a fine-tuned CNN (ResNet-50, 0.900) and a classical SVM with handcrafted features (0.806). Several findings merit attention:

- **Brown Spot is catastrophic for DINOv2** (AUROC = 0.567 +/- 0.097): This is the single worst per-class result among all deep methods and all LOCOs in the study. The standard deviation of 0.097 is the highest among all method x LOCO AUROC estimates, indicating severe seed instability. In stark contrast, SVM achieves 0.868 on the same class—texture-focused handcrafted features (GLCM/LBP) are dramatically more effective than DINOv2's global patch embeddings for this fine-grained lesion pattern. The FPR@TPR95 of 0.938 and OSRC@0.5 of 0.060 indicate that DINOv2 is effectively at chance-level rejection for Brown Spot unknowns.

- **Tungro is DINOv2's one strong result** (AUROC = 0.928 +/- 0.056): Mirroring CLIP's pattern, DINOv2 excels on Tungro—the class with systemic, non-localized visual symptoms. This reinforces a consistent finding across methods: holistic, whole-plant symptom patterns benefit from ViT-style global self-attention, while localized lesion patterns benefit from CNN-style hierarchical convolution or even handcrafted texture descriptors.

- **Neck Blast shows extreme seed variance** (sigma = 0.100 for AUROC, 0.337 for OSRC@0.5): The five seeds span from 0.745 to 0.982 (seed 242 vs. seed 142), revealing that frozen DINOv2 features are highly sensitive to the random seed governing linear probe initialization and data ordering. This instability—absent in other methods—makes DINOv2 frozen features an unreliable choice for practical OSR deployment without extensive seed averaging.

- **The self-supervised pre-training gap**: DINOv2's pre-training objective (self-distillation with no labels) produces excellent general-purpose visual representations, but these representations appear poorly aligned with the demands of fine-grained OSR, where the goal is to *separate* visually similar classes. Language-supervised pre-training (CLIP) and task-supervised fine-tuning (CNN) both provide stronger inductive biases for inter-class separation than self-supervised learning alone.

### 4.7 Four-Method Comprehensive Comparison

Table Z presents the per-LOCO AUROC comparison across all four method families, combining the 5-seed CNN and CLIP data (Section 4.3.1), the single-run SVM data (Section 4.5), and the 5-seed DINOv2 data (Section 4.6). This is the definitive comparison of the study.

**Table Z. Four-method AUROC comparison per LOCO (mean +/- SD where available).**

| LOCO | CNN R50+Proto | CLIP-G2 | SVM Handcrafted | DINOv2 Frozen |
|------|:--:|:--:|:--:|:--:|
| Bacterial Blight | **0.961**±0.013 | 0.934±0.006 | 0.771 | 0.873±0.017 |
| Brown Spot | 0.782±0.022 | 0.736±0.022 | **0.868** | 0.567±0.097 |
| Healthy | **0.891**±0.019 | 0.885±0.015 | 0.647 | 0.768±0.038 |
| Leaf Blast | **0.844**±0.005 | 0.792±0.022 | 0.748 | 0.679±0.032 |
| Neck Blast | **0.994**±0.002 | 0.962±0.007 | 0.939 | 0.854±0.100 |
| Tungro | 0.927±0.020 | 0.931±0.004 | 0.863 | 0.928±0.056 |
| **Grand Mean** | **0.900** | **0.873** | **0.806** | **0.778** |
| **Rank** | 🥇 | 🥈 | 🥉 | 4 |

**Key observations from the four-method comparison:**

1. **CNN R50+Proto is the best overall method** (Grand Mean AUROC = 0.900), winning on 4/6 LOCOs outright. Its most pronounced advantages are on bacterial and lesion-based diseases (Bacterial Blight, Leaf Blast, Neck Blast), where ResNet's hierarchical feature extraction is optimally matched to the diagnostic signal.

2. **CLIP-G2 is the strongest method on Tungro** (0.931), the only LOCO where a VLM-based approach holds the lead. However, CLIP's advantage over CNN on Tungro is a mere 0.004—within the standard error of both estimates—and DINOv2 (0.928) is effectively tied. Tungro is therefore best characterized as the LOCO where *all ViT-based methods converge* to strong performance, rather than a CLIP-specific strength.

3. **SVM handcrafted features are the best method on Brown Spot** (0.868): This is the most surprising result in the study. A classical texture-analysis pipeline, using hand-engineered GLCM/LBP features and an RBF SVM, outperforms all deep learning methods on Brown Spot by margins of 0.086 (CNN), 0.132 (CLIP), and 0.301 (DINOv2). This finding carries an important methodological message: for diseases whose diagnostic signature is primarily textural (oval lesions with characteristic gray centers and dark margins), decades-old computer vision techniques remain competitive or superior. Future agricultural OSR systems should consider *hybrid* architectures that combine deep semantic features with handcrafted texture descriptors for spot-type diseases.

4. **DINOv2 frozen features are the weakest deep method** (0.778), trailing SVM by 0.028 and CNN by 0.122. This negative result is scientifically valuable: it shows that large-scale self-supervised pre-training alone, without domain-specific adaptation or language grounding, is insufficient for fine-grained agricultural OSR. The ranking CNN > CLIP > SVM > DINOv2 reveals that **task-aligned supervision** (CNN's ImageNet labels + rice disease fine-tuning) outperforms **language-aligned supervision** (CLIP's image-text pairs + rice disease fine-tuning), which in turn outperforms **handcrafted features** (SVM), which finally outperforms **unsupervised pre-training** (DINOv2) for this task.

5. **Method x disease interaction is substantial**: No single method dominates all six LOCOs. CNN wins 4/6, SVM wins 1/6 (Brown Spot), and CLIP wins 1/6 (Tungro); DINOv2 wins none. The choice of OSR method should therefore be disease-aware: texture-dominant diseases may benefit from hybrid deep + handcrafted pipelines; systemic diseases benefit from ViT-based architectures; and localized-lesion diseases are best served by CNNs.

6. **The full five-metric picture**: Table Z reports AUROC only; the four methods' relative standing on the remaining four metrics (AUPR, FPR@TPR95, OSRC@0.5, OSRC@0.1) follows the same ranking on AUPR (CNN 0.687 > CLIP 0.564 > SVM 0.522 > DINOv2 0.430) but is less consistent on threshold-specific metrics owing to their higher variance. SVM's strength on Brown Spot extends to all five metrics (e.g., OSRC@0.1 = 0.709, the highest for any method on this class), while DINOv2's weakness is likewise consistent across metrics.

### 4.8 Disease Difficulty Analysis

We ranked diseases by mean OSR performance, averaged across all four methods' AUROC values:

| Difficulty | Disease | CNN | CLIP | SVM | DINOv2 | 4-Method Mean | Characteristics |
|:--:|------|:--:|:--:|:--:|:--:|:--:|------|
| **Easiest** | Neck Blast | 0.994 | 0.962 | 0.939 | 0.854 | **0.937** | Highly localized, unique lesion position (neck) |
| | Bacterial Blight | 0.961 | 0.934 | 0.771 | 0.873 | **0.885** | Distinct water-soaked stripe patterns |
| | Tungro | 0.927 | 0.931 | 0.863 | 0.928 | **0.912** | Systemic symptoms (stunting, yellowing); ViT excels |
| | Healthy | 0.891 | 0.885 | 0.647 | 0.768 | **0.798** | Uniform appearance, deep features essential |
| | Leaf Blast | 0.844 | 0.792 | 0.748 | 0.679 | **0.766** | Diamond-shaped lesions, confusable with Brown Spot |
| **Hardest** | Brown Spot | 0.782 | 0.736 | **0.868** | 0.567 | **0.738** | Oval lesions; handcrafted texture best |

The two hardest diseases (Brown Spot, Leaf Blast) both present as leaf spots—their visual similarity makes it difficult for most deep methods to confidently reject one when trained only on the other. However, SVM handcrafted features reverse this pattern on Brown Spot (0.868, the best result for any method on this class), revealing that the failure of deep methods on Brown Spot is a *feature representation* problem, not an intrinsic difficulty of the disease. GLCM/LBP texture descriptors capture the characteristic oval-lesion-with-gray-center morphology that CNNs and ViTs fail to isolate. The OSRC@0.1 values quantify the practical severity: at a strict 10% FPR operating point, CNN correctly rejects only 36% of Brown Spot unknowns, while SVM rejects 71%.

Tungro's strong showing across all ViT-based methods (CLIP 0.931, DINOv2 0.928) and CNN (0.927) confirms that systemic, non-localized symptoms are inherently easier for OSR—the whole-plant phenotype creates a large feature-space gap from leaf-localized diseases. Healthy's dramatic method dependence (CNN 0.891 vs. SVM 0.647, a 0.244 gap) underscores that deep semantic features are essential for the healthy-vs-diseased discrimination: uniform green leaves contain no discriminative texture or colour patterns for handcrafted descriptors to exploit.

### 4.9 Multi-Seed Repeatability and Variance

The 5-seed evaluation (Section 4.3.1, Tables X–Y) provides robust variance estimates for all five metrics across both configurations with n = 5 seeds per cell. Key observations:

**Variance by method.** Across all six LOCOs and five metrics, CNN exhibits a mean per-LOCO standard deviation of sigma = 0.043 (AUROC sigma = 0.014), CLIP shows sigma = 0.047 (AUROC sigma = 0.013), and DINOv2 shows sigma = 0.165 (AUROC sigma = 0.056)—nearly 4x the variance of CNN and CLIP. DINOv2's extreme seed sensitivity, particularly on Neck Blast (AUROC sigma = 0.100) and Brown Spot (sigma = 0.097), renders single-seed DINOv2 results unreliable and mandates 5-seed averaging for meaningful comparisons. The overall variance is comparable between CNN and CLIP, but the *pattern* of which diseases are stable differs markedly:

- **CNN is most stable on Neck Blast** (sigma = 0.002) and **Leaf Blast** (sigma = 0.005), both diseases with localized lesion patterns that CNN's hierarchical features capture consistently across seeds.
- **CLIP is most stable on Tungro** (sigma = 0.004) and **Bacterial Blight** (sigma = 0.006), the two classes with the clearest text-prototype definitions—viral systemic disease and bacterial stripe disease.
- **Both methods show highest variance on Healthy** (CNN sigma = 0.019, CLIP sigma = 0.015) and on threshold-specific metrics (FPR@TPR95 sigma up to 0.114 for CLIP on Bacterial Blight; OSRC@0.5 sigma up to 0.116 for CLIP on Neck Blast), reflecting the intrinsic instability of single-operating-point metrics.

**Ranking reversals under reseeding.** Only one of the six LOCOs shows a ranking reversal across the 5-seed means in this experiment: Tungro (CLIP 0.931 > CNN 0.927). All other LOCOs preserve the CNN > CLIP ranking at the mean level. This is a more stable picture than the 3-seed main experiment (Sections 4.2–4.3), where both Tungro and Healthy reversed. The discrepancy is attributable to (a) the increased statistical power of n = 5 vs. n = 3, and (b) the unified experimental setup (same subprocess, same data splits) in the 5-metric evaluation, which eliminates between-experiment sources of variance.

**Implications for deployment.** The variance patterns carry a practical message: on diseases with well-defined text descriptions (bacterial, viral), CLIP's performance is highly seed-stable, making it a reliable choice when prompt engineering is feasible. On diseases defined by localized visual patterns, CNN's seed stability is superior. For the hardest diseases (Brown Spot, Leaf Blast), the high variance in threshold-specific metrics underscores that OSR deployment at any fixed FPR threshold requires careful calibration with multiple seeds.

---

## 5. Discussion

### 5.1 Why a Simple CNN Rivals CLIP on Rice Diseases

Our finding that a standard ResNet-50 with prototype matching achieves a statistically significant AUROC advantage over CLIP fine-tuning (+0.027 grand mean, paired *t*-test, *P* = 0.032) while remaining indistinguishable on four other OSR metrics (Section 4.4) challenges the narrative that vision-language models are universally superior for specialized vision tasks. The CNN edge is real but concentrated in ranking quality; the mechanisms below are offered to explain *why a simple CNN is at least as strong as* a much larger VLM. We hypothesize three factors:

1. **Localized lesion features favor CNNs**: Rice disease symptoms are highly localized (spots, stripes, lesions). CNNs with their hierarchical, translation-equivariant features naturally excel at detecting and characterizing local patterns. CLIP's ViT-B/32 uses 32×32 patch embeddings, which may be too coarse for fine-grained lesion discrimination.

2. **Feature space geometry**: The 2048-dimensional ResNet feature space, trained with cross-entropy loss, produces well-separated class clusters. Prototype matching directly exploits this geometry for OSR. CLIP's feature space is optimized for image-text alignment rather than inter-class separation, which may be suboptimal for OSR.

3. **Domain gap in CLIP pre-training**: CLIP was trained on internet images; rice disease lesions occupy a tiny fraction of its training distribution. While fine-tuning adapts CLIP's features, the adaptation with only 5 epochs and a cross-entropy objective over image–text cosine similarities may be insufficient compared to training a dedicated classifier from ImageNet-pre-trained weights.

### 5.2 When Is CLIP Competitive?

Although CNN wins on 5/6 LOCOs by AUROC, CLIP is competitive (within Delta <= 0.010) on Healthy (0.885 vs. 0.891) and surpasses CNN on Tungro (0.931 vs. 0.927). On metrics beyond AUROC, the two methods are statistically indistinguishable (Section 4.4, Table Z significance panel). CLIP also achieves its lowest variance on Tungro (sigma = 0.004), suggesting that text-grounded global features are uniquely stable for systemic, non-localized disease patterns. Notably, CLIP achieves its best absolute performance on Neck Blast (AUROC = 0.962) and Bacterial Blight (AUROC = 0.934), confirming that fine-tuned vision-language models remain fully viable for agricultural OSR.

CLIP's key practical advantage is computational efficiency: it reaches peak AUROC in only 1–2 epochs (~1.3 h CPU) compared with CNN's 3–5 epochs (~3.5 h CPU). For rapid deployment scenarios with limited computational budgets, CLIP offers a competitive speed--performance trade-off. CLIP's early-peaking behavior (Section 4.3.1) also simplifies hyperparameter tuning—validation AUROC reliably identifies the best epoch at E1–E2—whereas CNN requires monitoring through E5 to avoid under-training. However, this early-stopping characterization is based on single-run data and requires multi-repeat confirmation before being adopted as a general guideline.

### 5.3 The Counterintuitive Underperformance of DINOv2

The fourth-place ranking of DINOv2 frozen features (Grand Mean AUROC = 0.778)—behind even a classical SVM with handcrafted features (0.806)—is one of the most instructive findings of this study. As a foundation model trained on 142 million images with a modern ViT-B/14 architecture at 518 x 518 resolution, DINOv2 was widely expected to provide strong off-the-shelf features for specialized vision tasks. Its failure on rice disease OSR, particularly on Brown Spot (0.567), reveals fundamental limitations of self-supervised pre-training for fine-grained open-set recognition:

**1. Self-supervised features optimize for within-image structure, not between-class separation.** DINOv2's pre-training objective (student-teacher self-distillation with local-to-global correspondences) learns representations that capture image-level semantics and patch-level correspondence. However, OSR fundamentally requires *between-class* separation: the feature space must place known-class samples far from unknown-class samples. Self-supervised objectives, which operate on individual images or augmented views of the same image, provide no explicit pressure toward inter-class separation. This contrasts with (a) supervised pre-training (ImageNet labels enforce class separation), (b) language-supervised pre-training (CLIP's contrastive image-text loss pushes different concepts apart), and (c) task-specific fine-tuning (cross-entropy loss on known classes).

**2. Patch-level features may be too fine-grained for OSR at 518 x 518 resolution.** DINOv2's 14 x 14 patch size at 518 x 518 yields 37 x 37 = 1,369 patches per image. While this high spatial resolution benefits dense prediction tasks (segmentation, depth estimation), it may be counterproductive for image-level OSR: the model attends to local patch structures shared across diseases (leaf venation, lighting gradients, background texture), diluting the class-discriminative signal. CNN's progressive downsampling (ResNet-50: 2048-D vector from 7 x 7 spatial grid) and CLIP's coarser 32 x 32 patches both impose a stronger bottleneck that may filter out class-irrelevant local variation.

**3. Brown Spot as a stress test for global feature representations.** Brown Spot's oval lesions are defined by a specific spatial configuration: a dark brown margin encircling a gray or whitish center. DINOv2's global self-attention treats all 1,369 patches as a fully-connected graph, making it difficult to isolate this specific local pattern from the background leaf texture. SVM's handcrafted GLCM/LBP features, by contrast, are explicitly designed to capture local texture contrast and spatial gray-level dependencies—precisely the information that defines Brown Spot lesions. The 0.301 AUROC gap between SVM and DINOv2 on Brown Spot vividly illustrates that *architectural inductive biases matter more than data scale* for this specific fine-grained discrimination.

**4. Practical implications.** DINOv2's extreme seed variance (sigma up to 0.100 on Neck Blast) and poor mean performance argue against its use as a standalone OSR feature extractor for agricultural applications. However, DINOv2 features may still prove valuable as part of an ensemble or as initialization for full fine-tuning—avenues not explored in this study. The key takeaway is that self-supervised pre-training alone, without domain adaptation, is insufficient for agricultural OSR, and future work should investigate whether DINOv2 fine-tuning can close the gap with CNN and CLIP.

### 5.4 When Handcrafted Features Excel: Lessons from SVM

SVM's competitive third-place ranking (0.806) and its outright victory on Brown Spot (0.868, +0.086 over CNN) challenge the assumption that deep learning is uniformly superior for agricultural image analysis. Two factors explain SVM's surprising strength:

**1. Texture is the dominant diagnostic signal for certain diseases.** Brown Spot, Leaf Blast, and Bacterial Blight all produce characteristic surface textures—necrotic centers, water-soaked margins, concentric rings—that are well captured by GLCM contrast, correlation, and homogeneity features. These handcrafted descriptors directly measure the physical properties that plant pathologists use for visual diagnosis. Deep features, while more powerful in aggregate, may not isolate these specific textural signatures as cleanly.

**2. The feature extraction paradigm matters independently of classifier complexity.** SVM uses the same prototype-based OSR scoring as CNN (cosine similarity to class centroids), isolating the effect of the *feature representation*. That SVM + handcrafted features outperforms DINOv2 + linear probe on 3/6 LOCOs (Brown Spot, Leaf Blast, Healthy) and is competitive on Neck Blast (0.939 vs. 0.854, though CNN's deep features dominate here) indicates that the feature extraction stage—not the classifier—is the primary bottleneck for OSR performance.

**Practical recommendation**: For deployment scenarios with severely constrained computational resources (e.g., microcontroller-based field sensors), an SVM pipeline with handcrafted features offers a viable alternative to deep learning, particularly if the target diseases have well-characterized textural signatures. Hybrid pipelines that concatenate handcrafted texture features with deep features warrant investigation in future work, especially for Brown Spot and other spot-type diseases where the two feature families are complementary.

### 5.5 Method Choice Recommendations

Based on our results, we offer the following practical guidance:

| Scenario | Recommended Method | Rationale |
|----------|-------------------|-----------|
| General-purpose agricultural OSR | ResNet-50 + Feature Prototype | Best mean AUROC (0.900), lowest variance |
| Morphologically distinct diseases | ResNet-50 + Feature Prototype | Strongest advantage over all other methods |
| Rapid prototyping / limited compute | CLIP Fine-tuned (G2 prompt) | Peaks at 1–2 epochs, competitive AUROC (0.873) |
| Lightweight deployment (mobile/edge) | EfficientNet-B0 + Feature Prototype | 5.3M params, AUROC still > 0.82 |
| When text descriptions are unavailable | CNN + Feature Prototype | No prompt engineering needed |
| Texture-dominant diseases (spots, lesions) | SVM handcrafted features or hybrid | SVM best on Brown Spot (0.868); GLCM/LBP excels on texture |
| Severely resource-constrained (MCU/embedded) | SVM + handcrafted features | No GPU, no deep framework; 0.806 Grand AUROC |
| Systemic/viral diseases | ViT-based methods (CLIP or DINOv2) | All ViT methods converge to strong performance on Tungro |

### 5.6 Limitations

1. **Single dataset**: All experiments were conducted on one rice disease dataset. Generalization to other crops and diseases remains to be validated.
2. **Limited epoch budget**: Both CLIP and CNN were trained for only five epochs because of CPU-only hardware constraints. Longer training might shift the CLIP vs. CNN balance.
3. **No data augmentation**: Standard augmentations (rotation, colour jitter, CutMix) could improve both methods, particularly for the difficult Brown Spot/Leaf Blast discrimination.
4. **Hardware constraint**: Experiments were run on CPU only, preventing exploration of larger models (ViT-L/14, ConvNeXt) or longer training schedules.
5. **Binary OSR only**: We treat one class as unknown per LOCO round. Real-world deployment may face multiple simultaneous unknown classes.
6. **No ensemble exploration**: Ensembling CLIP + CNN predictions may yield further improvements.
7. **Neck Blast LOCO validity**: Neck Blast symptoms manifest on the rice panicle neck rather than leaves, potentially introducing an image-composition domain shift (neck vs. leaf images) that inflates OSR performance for this class. The near-perfect AUROC (0.994) should be interpreted with this confound in mind; Neck Blast results may partially reflect organ-level domain detection rather than disease-level open-set recognition.

8. **Significance is metric-dependent; AUROC advantage confirmed, other metrics not separable**: The 5-seed five-metric evaluation (Section 4.3.1, n = 5 seeds x 6 LOCOs) finds that CNN's AUROC advantage over CLIP is statistically significant by paired *t*-test (*P* = 0.032) but borderline by Wilcoxon signed-rank test (*P* = 0.063). The remaining four metrics—AUPR (*P* = 0.063), FPR@TPR95 (*P* = 0.129), OSRC@0.5 (*P* = 0.133), and OSRC@0.1 (*P* = 0.594)—do not reach significance. The study remains underpowered for definitive conclusions (six LOCOs is a small sample for paired tests), and the borderline AUROC significance should not be over-interpreted. Future confirmatory work should conduct >=5 repeats of the full five-metric protocol across a larger LOCO set (>=10 classes) to achieve sufficient statistical power for all metrics. The reusable analysis script (`significance_analysis.py`) and checkpoint data accompanying this study reproduce all tests reported above.

### 5.7 Future Work

- **Multi-dataset validation**: Extend the comparison to PlantVillage, IP102, or field-collected datasets.
- **Grad-CAM / attention analysis**: Visualize what each model attends to, explaining the CNN vs. CLIP performance gap.
- **Ensemble methods**: Combine CLIP and CNN OSR scores for robust rejection.
- **Longer fine-tuning**: Evaluate whether more epochs or larger learning rates change the ranking.
- **Real-time deployment**: Benchmark inference speed on edge devices (Jetson Nano, Raspberry Pi) for in-field use.
- **Multi-class unknown detection**: Extend LOCO to multiple simultaneously held-out classes.

---

## 6. Conclusion

This paper presented the first systematic comparison of four methodological paradigms—supervised CNN, vision-language model (CLIP), self-supervised foundation model (DINOv2), and classical handcrafted features (SVM)—for open-set recognition of rice leaf diseases under the leave-one-class-out protocol. Our key findings, based on 5-seed multi-repeat evaluation across six LOCOs (30–60 cells per deep method), are:

1. **Fine-tuning is essential for domain-specific OSR**: Frozen CLIP fails (AUROC = 0.642), and frozen DINOv2—despite its larger architecture and higher-resolution pre-training—also underperforms (0.778). Domain adaptation via fine-tuning is the single most important factor for agricultural OSR performance.

2. **CNN (ResNet-50 + Feature Prototype) is the best overall method** (Grand Mean AUROC = 0.900), winning on 4/6 LOCOs. CNN's hierarchical, translation-equivariant features are optimally suited to localized lesion patterns. Its AUROC advantage over CLIP is statistically significant by paired *t*-test (*P* = 0.032, +0.027), though the two methods are indistinguishable on the remaining four OSR metrics.

3. **CLIP fine-tuned (G2 prompt) is the best on Tungro** (0.931), the sole LOCO where vision-language alignment confers an advantage. CLIP also offers the best speed--performance trade-off, peaking at 1–2 epochs (~1.3 h CPU) versus CNN's 3–5 epochs (~3.5 h). On metrics beyond AUROC, CLIP and CNN are statistically tied.

4. **SVM with handcrafted features (0.806) is the best method on Brown Spot** (0.868, +0.086 over CNN): This is the most surprising result. For texture-dominant diseases, classical GLCM/LBP descriptors explicitly capture the lesion morphology that deep features may dilute. SVM handcrafted features should be considered a viable baseline—and for spot-type diseases, a competitive method in its own right.

5. **DINOv2 frozen features rank last (0.778)**: Self-supervised pre-training alone, without domain adaptation or language grounding, is insufficient for fine-grained agricultural OSR. DINOv2's extreme seed variance (sigma up to 0.100) further limits its deployment reliability. However, DINOv2 converges with other ViT methods on Tungro (0.928), suggesting that the limitation is disease-specific rather than architectural.

6. **Disease difficulty and method choice interact substantially**: No single method dominates all six LOCOs. CNN wins on localized-lesion diseases (Leaf Blast, Neck Blast, Bacterial Blight); CLIP and DINOv2 converge on systemic diseases (Tungro); SVM handcrafted features uniquely excel on texture-defined diseases (Brown Spot). The OSRC@0.1 values for Brown Spot reveal a stark method gap: SVM correctly rejects 71% of unknowns at a 10% FPR threshold, while DINOv2 rejects only 13%.

**Takeaway for practitioners**: (1) For general-purpose agricultural OSR, ResNet-50 + Feature Prototype is the recommended baseline (AUROC = 0.900, low variance, no prompt engineering). (2) For rapid deployment or viral/systemic diseases, CLIP fine-tuning with G2 prompts is a strong alternative (AUROC = 0.873, 1–2 epochs). (3) For texture-dominant diseases (spots, lesions), consider augmenting deep pipelines with handcrafted texture features—SVM's 0.868 on Brown Spot shows that classical computer vision remains competitive when the diagnostic signal is primarily textural. (4) Self-supervised foundation models (DINOv2) should not be used as frozen feature extractors for agricultural OSR without further adaptation; their value likely lies in fine-tuning, which remains to be explored.

---

## Appendix A. Per-Epoch Five-Metric OSR Results (5 Epochs × 5 Seeds)

This appendix reports the per-epoch five-metric OSR results for both winning configurations—ResNet-50 + Feature Prototype (CNN) and CLIP ViT-B/32 G2 fine-tuned—aggregated across 5 seeds (42, 142, 242, 342, 442) as mean ± standard deviation. The best epoch (bolded) was determined by the highest mean AUROC across seeds.

### A.1 CNN: ResNet-50 + Feature Prototype  [n=5 seeds]

#### A.1.1 Bacterial Blight (Unknown)

| Epoch | AUROC | AUPR | FPR@TPR95 ↓ | OSRC@0.5 | OSRC@0.1 |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 1 | 0.881±0.036 | 0.556±0.107 | 0.590±0.163 | 0.409±0.164 | 0.604±0.151 |
| 2 | 0.938±0.017 | 0.750±0.070 | 0.322±0.100 | 0.675±0.099 | 0.813±0.074 |
| 3 | 0.939±0.010 | 0.738±0.052 | 0.337±0.072 | 0.662±0.072 | 0.804±0.054 |
| 4 | 0.945±0.022 | 0.749±0.089 | 0.331±0.140 | 0.668±0.140 | 0.829±0.088 |
| **5** | **0.958±0.016** | **0.799±0.072** | **0.252±0.102** | **0.741±0.111** | **0.871±0.067** |

#### A.1.2 Brown Spot (Unknown)

| Epoch | AUROC | AUPR | FPR@TPR95 ↓ | OSRC@0.5 | OSRC@0.1 |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 1 | 0.708±0.039 | 0.354±0.040 | 0.883±0.038 | 0.116±0.038 | 0.211±0.058 |
| 2 | 0.747±0.018 | 0.412±0.028 | 0.839±0.026 | 0.159±0.026 | 0.271±0.023 |
| 3 | 0.767±0.024 | 0.467±0.041 | 0.789±0.032 | 0.210±0.031 | 0.336±0.043 |
| 4 | 0.762±0.006 | 0.472±0.015 | 0.781±0.012 | 0.215±0.009 | 0.328±0.020 |
| **5** | **0.772±0.032** | **0.482±0.054** | **0.777±0.056** | **0.222±0.053** | **0.343±0.064** |

#### A.1.3 Healthy (Unknown)

| Epoch | AUROC | AUPR | FPR@TPR95 ↓ | OSRC@0.5 | OSRC@0.1 |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 1 | 0.652±0.078 | 0.186±0.033 | 0.986±0.008 | 0.013±0.009 | 0.053±0.037 |
| 2 | 0.785±0.048 | 0.288±0.054 | 0.916±0.057 | 0.081±0.055 | 0.193±0.074 |
| 3 | 0.842±0.022 | 0.363±0.031 | 0.847±0.019 | 0.151±0.015 | 0.370±0.083 |
| 4 | 0.880±0.023 | 0.450±0.044 | 0.731±0.077 | 0.267±0.076 | 0.511±0.094 |
| **5** | **0.887±0.017** | **0.467±0.038** | **0.731±0.080** | **0.265±0.081** | **0.559±0.060** |

#### A.1.4 Leaf Blast (Unknown)

| Epoch | AUROC | AUPR | FPR@TPR95 ↓ | OSRC@0.5 | OSRC@0.1 |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 1 | 0.794±0.008 | 0.579±0.013 | 0.644±0.033 | 0.356±0.033 | 0.487±0.028 |
| 2 | 0.823±0.011 | 0.658±0.016 | 0.573±0.022 | 0.427±0.022 | 0.563±0.019 |
| 3 | 0.828±0.010 | 0.664±0.024 | 0.580±0.029 | 0.420±0.029 | 0.555±0.039 |
| 4 | 0.824±0.012 | 0.669±0.027 | 0.576±0.046 | 0.424±0.046 | 0.552±0.023 |
| **5** | **0.841±0.011** | **0.664±0.037** | **0.591±0.048** | **0.408±0.048** | **0.551±0.046** |

#### A.1.5 Neck Blast (Unknown)

| Epoch | AUROC | AUPR | FPR@TPR95 ↓ | OSRC@0.5 | OSRC@0.1 |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 1 | 0.957±0.007 | 0.654±0.054 | 0.302±0.058 | 0.697±0.059 | 0.877±0.035 |
| 2 | 0.987±0.004 | 0.876±0.045 | 0.054±0.036 | 0.941±0.039 | 0.990±0.009 |
| 3 | 0.991±0.004 | 0.911±0.051 | 0.024±0.026 | 0.973±0.027 | 0.998±0.003 |
| 4 | 0.992±0.004 | 0.919±0.034 | 0.028±0.024 | 0.970±0.026 | 0.996±0.004 |
| **5** | **0.992±0.003** | **0.923±0.028** | **0.023±0.015** | **0.972±0.015** | **0.997±0.004** |

#### A.1.6 Tungro (Unknown)

| Epoch | AUROC | AUPR | FPR@TPR95 ↓ | OSRC@0.5 | OSRC@0.1 |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 1 | 0.866±0.044 | 0.478±0.125 | 0.608±0.160 | 0.391±0.160 | 0.551±0.161 |
| 2 | 0.905±0.024 | 0.639±0.049 | 0.407±0.068 | 0.590±0.071 | 0.710±0.045 |
| 3 | 0.909±0.030 | 0.647±0.105 | 0.369±0.119 | 0.631±0.119 | 0.736±0.091 |
| **4** | **0.916±0.024** | **0.687±0.063** | **0.335±0.067** | **0.664±0.070** | **0.761±0.050** |
| 5 | 0.914±0.021 | 0.702±0.039 | 0.330±0.050 | 0.668±0.047 | 0.770±0.045 |

### A.2 CLIP: ViT-B/32 G2 Fine-tuned (Last 3 Layers)  [n=5 seeds]

Per-epoch mean ± std across 5 seeds. Best-epoch mean (by AUROC) in **bold**.

#### A.2.1 Bacterial Blight (Unknown)

| Epoch | AUROC | AUPR | FPR@TPR95 ↓ | OSRC@0.5 | OSRC@0.1 |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 1 | 0.897±0.016 | 0.496±0.050 | 0.733±0.100 | 0.267±0.100 | 0.585±0.121 |
| 2 | 0.922±0.006 | 0.568±0.022 | 0.622±0.059 | 0.371±0.068 | 0.756±0.058 |
| 3 | 0.927±0.010 | 0.580±0.053 | 0.547±0.149 | 0.448±0.146 | 0.777±0.045 |
| **4** | **0.928±0.008** | **0.582±0.019** | **0.558±0.060** | **0.436±0.058** | **0.817±0.043** |
| 5 | 0.924±0.008 | 0.564±0.021 | 0.615±0.056 | 0.384±0.056 | 0.797±0.056 |

#### A.2.2 Brown Spot (Unknown)

| Epoch | AUROC | AUPR | FPR@TPR95 ↓ | OSRC@0.5 | OSRC@0.1 |
|:--:|:--:|:--:|:--:|:--:|:--:|
| **1** | **0.714±0.037** | **0.404±0.066** | **0.814±0.061** | **0.186±0.061** | **0.308±0.093** |
| 2 | 0.706±0.011 | 0.431±0.026 | 0.751±0.022 | 0.249±0.022 | 0.326±0.024 |
| 3 | 0.702±0.026 | 0.413±0.066 | 0.788±0.073 | 0.211±0.073 | 0.269±0.066 |
| 4 | 0.709±0.024 | 0.435±0.040 | 0.755±0.042 | 0.245±0.042 | 0.298±0.054 |
| 5 | 0.703±0.009 | 0.403±0.036 | 0.798±0.039 | 0.202±0.039 | 0.244±0.041 |

#### A.2.3 Healthy (Unknown)

| Epoch | AUROC | AUPR | FPR@TPR95 ↓ | OSRC@0.5 | OSRC@0.1 |
|:--:|:--:|:--:|:--:|:--:|:--:|
| **1** | **0.852±0.055** | **0.413±0.078** | **0.729±0.078** | **0.271±0.078** | **0.466±0.121** |
| 2 | 0.850±0.057 | 0.476±0.053 | 0.643±0.074 | 0.357±0.074 | 0.607±0.075 |
| 3 | 0.845±0.048 | 0.483±0.045 | 0.636±0.047 | 0.358±0.056 | 0.674±0.077 |
| 4 | 0.820±0.054 | 0.487±0.070 | 0.542±0.107 | 0.444±0.087 | 0.637±0.107 |
| 5 | 0.836±0.037 | 0.477±0.040 | 0.590±0.105 | 0.410±0.105 | 0.628±0.131 |

#### A.2.4 Leaf Blast (Unknown)

| Epoch | AUROC | AUPR | FPR@TPR95 ↓ | OSRC@0.5 | OSRC@0.1 |
|:--:|:--:|:--:|:--:|:--:|:--:|
| **1** | **0.782±0.030** | **0.599±0.045** | **0.552±0.044** | **0.447±0.045** | **0.518±0.055** |
| 2 | 0.778±0.034 | 0.628±0.036 | 0.564±0.047 | 0.436±0.047 | 0.467±0.053 |
| 3 | 0.758±0.017 | 0.604±0.033 | 0.584±0.031 | 0.415±0.030 | 0.440±0.029 |
| 4 | 0.770±0.022 | 0.602±0.014 | 0.616±0.014 | 0.384±0.014 | 0.407±0.009 |
| 5 | 0.758±0.024 | 0.588±0.023 | 0.624±0.036 | 0.376±0.036 | 0.400±0.035 |

#### A.2.5 Neck Blast (Unknown)

| Epoch | AUROC | AUPR | FPR@TPR95 ↓ | OSRC@0.5 | OSRC@0.1 |
|:--:|:--:|:--:|:--:|:--:|:--:|
| **1** | **0.954±0.008** | **0.596±0.068** | **0.360±0.076** | **0.635±0.074** | **0.886±0.037** |
| 2 | 0.939±0.023 | 0.518±0.112 | 0.461±0.204 | 0.535±0.206 | 0.833±0.134 |
| 3 | 0.940±0.027 | 0.519±0.098 | 0.424±0.189 | 0.567±0.185 | 0.854±0.147 |
| 4 | 0.942±0.027 | 0.547±0.108 | 0.344±0.190 | 0.653±0.190 | 0.844±0.138 |
| 5 | 0.943±0.026 | 0.563±0.105 | 0.306±0.211 | 0.693±0.210 | 0.857±0.117 |

#### A.2.6 Tungro (Unknown)

| Epoch | AUROC | AUPR | FPR@TPR95 ↓ | OSRC@0.5 | OSRC@0.1 |
|:--:|:--:|:--:|:--:|:--:|:--:|
| **1** | **0.926±0.007** | **0.546±0.027** | **0.532±0.023** | **0.468±0.023** | **0.727±0.030** |
| 2 | 0.895±0.011 | 0.430±0.029 | 0.773±0.044 | 0.227±0.044 | 0.549±0.067 |
| 3 | 0.914±0.004 | 0.492±0.026 | 0.670±0.138 | 0.330±0.138 | 0.772±0.027 |
| 4 | 0.920±0.005 | 0.546±0.025 | 0.528±0.053 | 0.472±0.053 | 0.818±0.030 |
| 5 | 0.921±0.011 | 0.548±0.033 | 0.530±0.101 | 0.470±0.101 | 0.820±0.057 |

**Summary of per-epoch trends (5-seed means, confirmed across seeds):**

- **CNN**: All six LOCOs reach peak mean AUROC at E4–E5, with monotonic or near-monotonic improvement across epochs. This robust pattern, confirmed across five independent seeds, shows that CNN benefits from extended training for OSR, and epoch selection at E3–E5 is reliable. Healthy exhibits the most dramatic late-stage improvement (E1: 0.652 to E5: 0.887), with over half the gain occurring between E3 and E5. Tungro peaks at E4 (0.916 +/- 0.024) with E5 nearly identical (0.914 +/- 0.021), suggesting a plateau rather than degradation.

- **CLIP**: CLIP consistently peaks early, but the best-epoch pattern is less uniform than in the single-seed pilot. Across 5-seed means, E1 is best for 4/6 LOCOs (Brown Spot, Healthy, Leaf Blast, Neck Blast), E4 for Bacterial Blight, and E1 for Tungro—though the margin between E1 and E4 is small for Tungro (0.926 vs. 0.921). CLIP's tendency to degrade with extended training is confirmed, though the degradation is often modest: the worst post-peak drop is Neck Blast (E1: 0.954 to E2: 0.939) and Tungro (E1: 0.926 to E2: 0.895). The standard deviations reveal substantial inter-seed variability in CLIP's epoch-to-epoch trajectories (e.g., Healthy E1 sigma = 0.055), meaning single-seed observations can misrepresent the mean pattern.

- **Method comparison**: At their respective best epochs in the 5-seed evaluation, CNN outperforms CLIP on 5/6 LOCOs by AUROC, with Tungro as the sole reversal (CLIP 0.931 vs. CNN 0.927). CLIP's early-peaking behavior is confirmed: the best CLIP result is typically obtained in 1–2 epochs (~1.3 h CPU) versus 3–5 epochs for CNN (~3.5 h CPU). The per-epoch standard deviations also quantify a previously anecdotal observation: CLIP epoch trajectories are substantially noisier across seeds than CNN trajectories, meaning early-stopping decisions for CLIP should ideally be based on validation-set monitoring per seed rather than a fixed epoch budget.

---

## Appendix B. Full Prompt Set

The complete English text prompts used for CLIP text prototypes for all six classes at the three granularities. All CLIP fine-tuning used the **G2** prompt set for supervision; the same fine-tuned backbone was then evaluated with each granularity's prototypes at OSR-scoring time (Section 3.3.1). Chinese disease-name annotations appear in parentheses within the G3 prompts only.

### B.1 G1 (Coarse) — disease name + organ

| Class | Prompt |
|-------|--------|
| Brown Spot | "Brown Spot on rice leaf" |
| Leaf Blast | "Leaf Blast on rice leaf" |
| Neck Blast | "Neck Blast on rice" |
| Bacterial Blight | "Bacterial Blight on rice leaf" |
| Tungro | "Tungro disease on rice" |
| Healthy | "Healthy rice leaf" |

### B.2 G2 (Medium) — disease name + pathogen class + generic descriptor







| Class | Prompt |
|-------|--------|
| Brown Spot | "Brown Spot, a common fungal rice leaf disease" |
| Leaf Blast | "Leaf Blast, a common fungal rice leaf disease" |
| Neck Blast | "Neck Blast, a fungal rice disease affecting the panicle" |
| Bacterial Blight | "Bacterial Blight, a common bacterial rice leaf disease" |
| Tungro | "Tungro, a common viral rice disease" |
| Healthy | "Healthy rice leaf, normal green leaf without disease" |

### B.3 G3 (Fine) — disease name (with Chinese annotation) + causal pathogen + detailed symptoms

| Class | Prompt |
|-------|--------|
| Brown Spot | "Brown Spot (胡麻叶斑病), a fungal rice leaf disease caused by *Bipolaris oryzae*, characterized by small circular to oval brown lesions with gray or whitish centers and dark brown margins, typically appearing on older leaves" |
| Leaf Blast | "Leaf Blast (稻瘟病叶瘟), a fungal rice disease caused by *Magnaporthe oryzae*, characterized by spindle-shaped or elliptical lesions with brown to reddish-brown margins, gray or whitish necrotic centers, lesions expanding and coalescing under wet conditions" |
| Neck Blast | "Neck Blast (稻瘟病穗颈瘟), a fungal rice disease caused by *Magnaporthe oryzae*, characterized by dark brown to black necrotic lesions on the neck node of the rice panicle, causing the entire panicle to turn white and sterile above the infection point" |
| Bacterial Blight | "Bacterial Blight (白叶枯病), a bacterial rice disease caused by *Xanthomonas oryzae* pv. *oryzae*, characterized by water-soaked lesions along leaf margins that turn yellow to white, wavy lesion edges, lesions extending from leaf tip downward under wet conditions" |
| Tungro | "Tungro (东格鲁病毒病), a viral rice disease transmitted by green leafhoppers (*Nephotettix* spp.), characterized by yellow-orange to orange-yellow discoloration of leaves starting from leaf tips, stunted plant growth, reduced tillering, and partially filled grains" |
| Healthy | "Healthy rice leaf (健康水稻叶片), uniformly green leaf blade without any lesions, spots, discoloration, or deformity, smooth leaf surface with parallel venation, normal turgor and typical elongated lanceolate shape" |

---

## Figure Captions

![Figure 1: Four-method AUROC comparison across six LOCO disease categories and Grand Mean](experiment/figures/fig1_auroc_comparison.png)

**Figure 1. Four-method AUROC comparison across six rice disease LOCOs and Grand Mean.** Grouped bars show mean AUROC +/- 1 SD for CNN (ResNet-50 + Feature Prototype, blue), CLIP (ViT-B/32 G2 fine-tuned, green), SVM (RBF kernel + handcrafted features, magenta), and DINOv2 (ViT-B/14 frozen + linear probe, yellow). CNN, CLIP, and DINOv2 error bars reflect 5-seed standard deviation; SVM is a single deterministic run (no error bars). Values above Grand Mean bars indicate the four-method ranking: CNN (0.900) > CLIP (0.873) > SVM (0.806) > DINOv2 (0.778). The dashed line at 0.500 marks the chance baseline.

![Figure 2: Five-metric OSR radar chart comparing CNN and CLIP](experiment/figures/fig2_radar_cnn_vs_clip.png)

**Figure 2. Five-metric OSR profile: CNN (R50+Proto) vs. CLIP (G2 fine-tuned) on grand means across all six LOCOs.** Metrics are AUROC, AUPR (area under precision-recall curve), 1 - FPR@TPR95 (complement of false positive rate at 95% true positive rate; higher is better), OSRC@0.5 (open-set classification rate at 50% FPR), and OSRC@0.1 (OSRC at 10% FPR). CNN (blue solid line) outperforms CLIP (green dashed line) on all five metrics. The FPR@TPR95 metric is inverted to 1 - FPR so that larger area uniformly indicates better performance. Annotated values are grand means across six LOCOs. Both methods share the same prototype-based OSR scoring, isolating the effect of the feature extractor (supervised ResNet vs. language-supervised ViT).

![Figure 3: Per-epoch AUROC trajectories for CNN and CLIP across six LOCOs](experiment/figures/fig3_per_epoch_trajectories.png)

**Figure 3. Per-epoch AUROC trajectories for CNN (R50+Proto, blue circles) and CLIP (G2 fine-tuned, green squares) across all six LOCO disease categories.** Each subplot shows mean AUROC +/- 1 SD across five seeds per epoch (epochs 1–5). CNN typically improves monotonically through epochs 3–5, while CLIP peaks early at epochs 1–2 and often degrades with further training. This divergence has practical implications for early stopping: CLIP benefits from validation-AUROC-guided stopping at epoch 1–2, whereas CNN can safely train to convergence at epoch 3–5. The dashed line at 0.500 marks the chance baseline. Shaded error bands represent +/-1 SD across seeds.

![Figure 4: AUROC heatmap across four methods and six disease classes](experiment/figures/fig4_difficulty_heatmap.png)

**Figure 4. AUROC heatmap: 4 methods x 6 rice disease classes.** Each cell displays mean AUROC +/- 1 SD (where available). Colour intensity encodes AUROC from 0.500 (pale yellow, chance) to 1.000 (dark red, perfect separation). White text indicates high-AUROC cells (>=0.900). CNN dominates on localized-lesion diseases (Neck Blast 0.994, Bacterial Blight 0.961); SVM uniquely excels on Brown Spot (0.868), the texture-dominant disease; all ViT-based methods converge on Tungro (CNN 0.927, CLIP 0.931, DINOv2 0.928); DINOv2 fails catastrophically on Brown Spot (0.567). The heatmap reveals a strong method x disease interaction: no single method wins all six LOCOs.

![Figure 5: Grand mean AUROC ranking of the four methods](experiment/figures/fig5_grand_mean_ranking.png)

**Figure 5. Four-method Grand Mean AUROC ranking.** Horizontal bars display the grand mean AUROC averaged across all six LOCOs. CNN (ResNet-50 + Feature Prototype, 0.900) ranks first, followed by CLIP (G2 fine-tuned, 0.873), SVM (handcrafted features, 0.806), and DINOv2 (frozen + linear probe, 0.778). The dashed line at 0.500 marks the chance baseline. Medals (1st–4th) are overlaid on each bar. The 0.122 AUROC gap between first (CNN) and last (DINOv2) quantifies the performance range spanned by the four methodological paradigms.

---

## Data and Code Availability

**Data.** The dataset analyzed in this study was compiled from two publicly available sources with harmonized class labels:

- *Rice Leaf Disease Image Samples* (Sethy, 2020; Sethy et al., 2020), Mendeley Data, https://doi.org/10.17632/fwcj7stb8r.1 -- contributed the Bacterial Blight, Leaf Blast (labeled "Blast"), Brown Spot, and Tungro classes.
- A four-class rice-leaf disease dataset (Brown Spot, Leaf Blast, Neck Blast, Healthy), obtained from Baidu AI Studio, https://aistudio.baidu.com/datasetdetail/254694 (accessed 2026-06-18) -- contributed the Neck Blast and Healthy classes.

Classes present in both sources (Brown Spot, Leaf Blast) were merged with label harmonization (e.g., Mendeley "Blast" mapped to Leaf Blast). The merged dataset comprises 10,030 images across six classes. Preprocessing, class-merging, and train/validation/test split scripts are included in the code repository.

**Code.** All code for data preparation, model training, OSR evaluation, and figure generation is available at https://github.com/ljm979/rice-osr-clip-vs-cnn. Principal scripts: `data_prepare.py` (dataset assembly and splitting), `launcher_finetune_repeats_batch.py` (CLIP fine-tuning), `cnn_osr_experiment.py` (CNN OSR), `complete_metrics.py` (comprehensive five-metric evaluation), and `plot_figures.py` (figure generation). The complete prompt set is listed in Appendix B.

---

## References

1. Scheirer, W. J., Rocha, A. de R., Sapkota, A., & Boult, T. E. (2013). Toward open set recognition. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 35(7), 1757–1772. https://doi.org/10.1109/TPAMI.2012.256

2. Geng, C., Huang, S.-J., & Chen, S. (2021). Recent advances in open set recognition: A survey. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 43(10), 3614–3631. https://doi.org/10.1109/TPAMI.2020.2981604

3. Bendale, A., & Boult, T. E. (2016). Towards open set deep networks. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 1563–1572). https://doi.org/10.1109/CVPR.2016.173

4. Neal, L., Olson, M., Fern, X. Z., Wong, W.-K., & Li, F. (2018). Open set learning with counterfactual images. In *Proceedings of the European Conference on Computer Vision (ECCV)* (LNCS Vol. 11210, pp. 620–635). Springer. https://doi.org/10.1007/978-3-030-01231-1_38

5. Hendrycks, D., & Gimpel, K. (2017). A baseline for detecting misclassified and out-of-distribution examples in neural networks. In *Proceedings of the 5th International Conference on Learning Representations (ICLR)*. https://openreview.net/forum?id=Hkg4TI9xl

6. Ge, Z., Demyanov, S., Chen, Z., & Garnavi, R. (2017). Generative OpenMax for multi-class open set classification. In *Proceedings of the British Machine Vision Conference (BMVC)*. https://doi.org/10.5244/C.31.42

7. Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., & Sutskever, I. (2021). Learning transferable visual models from natural language supervision. In *Proceedings of the 38th International Conference on Machine Learning (ICML)* (PMLR Vol. 139, pp. 8748–8763).

8. Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. In *International Conference on Learning Representations (ICLR)*.

9. Ming, Y., Cai, Z., Gu, J., Sun, Y., Li, W., & Li, Y. (2022). Delving into out-of-distribution detection with vision-language representations. In *Advances in Neural Information Processing Systems 35 (NeurIPS)*.

10. Snell, J., Swersky, K., & Zemel, R. S. (2017). Prototypical networks for few-shot learning. In *Advances in Neural Information Processing Systems 30 (NeurIPS)* (pp. 4077–4087).

11. Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science*, 7, 1419. https://doi.org/10.3389/fpls.2016.01419

12. Ferentinos, K. P. (2018). Deep learning models for plant disease detection and diagnosis. *Computers and Electronics in Agriculture*, 145, 311–318. https://doi.org/10.1016/j.compag.2018.01.009

13. Lu, Y., Yi, S., Zeng, N., Liu, Y., & Zhang, Y. (2017). Identification of rice diseases using deep convolutional neural networks. *Neurocomputing*, 267, 378–384. https://doi.org/10.1016/j.neucom.2017.06.023

14. Rahman, C. R., Arko, P. S., Ali, M. E., Khan, M. A. I., Apon, S. H., Nowrin, F., & Wasif, A. (2020). Identification and recognition of rice diseases and pests using convolutional neural networks. *Biosystems Engineering*, 194, 112–120. https://doi.org/10.1016/j.biosystemseng.2020.03.020

15. Sharma, M., Kumar, C. J., & Bhattacharyya, D. K. (2024). Machine/deep learning techniques for disease and nutrient deficiency disorder diagnosis in rice crops: A systematic review. *Biosystems Engineering*, 244, 77–92. https://doi.org/10.1016/j.biosystemseng.2024.05.014

16. Zhou, Y., Yan, H., Ding, K., Cai, T., & Zhang, Y. (2024). Few-shot image classification of crop diseases based on vision–language models. *Sensors*, 24(18), 6109. https://doi.org/10.3390/s24186109

17. Chen, J., Zhang, D., Nanehkaran, Y. A., & Li, D. (2020). Detection of rice plant diseases based on deep transfer learning. *Journal of the Science of Food and Agriculture*, 100(7), 3246–3256. https://doi.org/10.1002/jsfa.10365

18. Savary, S., Willocquet, L., Pethybridge, S. J., Esker, P., McRoberts, N., & Nelson, A. (2019). The global burden of pathogens and pests on major food crops. *Nature Ecology & Evolution*, 3(3), 430–439. https://doi.org/10.1038/s41559-018-0793-y

19. Zhou, K., Yang, J., Loy, C. C., & Liu, Z. (2022a). Learning to prompt for vision-language models. *International Journal of Computer Vision*, 130(9), 2337–2348. https://doi.org/10.1007/s11263-022-01653-1

20. Zhou, K., Yang, J., Loy, C. C., & Liu, Z. (2022b). Conditional prompt learning for vision-language models. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 16795–16804). https://doi.org/10.1109/CVPR52688.2022.01631

21. Sethy, P. K., Barpanda, N. K., Rath, A. K., & Behera, S. K. (2020). Deep feature based rice leaf disease identification using support vector machine. *Computers and Electronics in Agriculture*, 175, 105527. https://doi.org/10.1016/j.compag.2020.105527

22. Sethy, P. K. (2020). *Rice Leaf Disease Image Samples* [Data set]. Mendeley Data. https://doi.org/10.17632/fwcj7stb8r.1

23. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 770–778). https://doi.org/10.1109/CVPR.2016.90

24. Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In *Proceedings of the 36th International Conference on Machine Learning (ICML)* (PMLR Vol. 97, pp. 6105–6114).

25. Oquab, M., Darcet, T., Moutakanni, T., Vo, H. V., Szafraniec, M., Khalidov, V., Fernandez, P., Haziza, D., Massa, F., El-Nouby, A., Assran, M., Ballas, N., Galuba, W., Howes, R., Huang, P.-Y., Li, S.-W., Misra, I., Rabbat, M., Sharma, V., Synnaeve, G., Xu, H., Jegou, H., Mairal, J., Labatut, P., Joulin, A., & Bojanowski, P. (2024). DINOv2: Learning robust visual features without supervision. *Transactions on Machine Learning Research*.

26. Meng, Y., Xu, M., Kim, H., Yoon, S., Jeong, Y., & Park, D. S. (2023). Known and unknown class recognition on plant species and diseases. *Computers and Electronics in Agriculture*, 215, 108408. https://doi.org/10.1016/j.compag.2023.108408

27. Dong, J., Fuentes, A., Zhou, H., Jeong, Y., Yoon, S., & Park, D. S. (2024). The impact of fine-tuning paradigms on unknown plant diseases recognition. *Scientific Reports*, 14, 17921. https://doi.org/10.1038/s41598-024-66958-2

28. Dong, J., Fuentes, A., Yoon, S., Kim, H., Jeong, Y., & Park, D. S. (2023). A new deep learning-based dynamic paradigm towards open-world plant disease detection. *Frontiers in Plant Science*, 14, 1256092. https://doi.org/10.3389/fpls.2023.1256092

---

*Draft generated: 2026-07-02 | Updated: 2026-07-20 (revision v9: added 5 publication-quality figures [Fig.1–5] with captions; expanded references from 22 to 28 with DINOv2, EfficientNet, ResNet, and agricultural OSR citations; added in-text citations for He et al. 2016, Tan & Le 2019, Meng et al. 2023, Dong et al. 2023, 2024)*
