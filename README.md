# Generative Prompt Age Estimation

**CAP6415 Kaggle competition** · Author: *&lt;your name&gt;*

Each image in this competition is an AI-generated portrait, and the label is the **age written in the text prompt** that produced it
(e.g. *"a portrait of a 45 year old person"*). The task is to recover that prompt age from the pixels alone.

This solution uses **CLIP image embeddings from two pretrained backbones**, multi-view test-time and train-time augmentation,
**RBF support-vector regression in log-age space**, CLIP **zero-shot age prompts** as an extra signal, a **non-negative stacking blend**
learned from out-of-fold predictions, and a final **snap to the 26 prompt ages** used by the dataset.

| | Value |
|---|---|
| Cross-validated MAE (nested 5-fold × 3) | **3.67 years** (3.91 before snapping) |
| Cross-validated RMSE | 5.39 years |
| Exact prompt-age hits | 39% |
| Kaggle leaderboard | *&lt;fill in your public / private score&gt;* |
| Runtime | ~3 min on a Colab T4 GPU, ~30 min on a 2-core CPU |

---

## 1. Quick start (Google Colab, one click)

1. Open [Colab](https://colab.research.google.com) → **File → Open notebook → GitHub** tab → paste this repository's URL → pick `age_estimation_colab.ipynb`
   (or download the notebook and use **File → Upload notebook**).
2. **Runtime → Change runtime type → T4 GPU** (CPU works too, just slower).
3. **Runtime → Run all**. When cell 2 shows an upload button, select **both** zips:
   - the competition zip (`images/`, `training.csv`, `test.csv`, `sample-solution.csv`)
   - the separate test-set zip (`GenerativePromptAgeEstimation-testset.zip`)
4. `submission.csv` downloads automatically at the end. Upload it to Kaggle.

The notebook is self-contained (it does not need the `.py` files) and was verified to produce a byte-identical
`submission.csv` to the one committed here.

## 2. Reproduce from the command line

```bash
git clone <this repo> && cd generative-prompt-age-estimation
mkdir data && cp /path/to/*.zip data/      # both competition zips
bash run_all.sh                            # -> submission.csv
```

`run_all.sh` runs these steps (each can be run on its own):

```bash
pip install -r requirements.txt
python download_weights.py --out weights                       # CLIP checkpoints, SHA-256 checked
python extract_clip.py --data data --model ViT-B-16 --weights weights/vit_b_16-laion400m_e32-55e67d44.pt --out feats/clip_b16.npz
python extract_clip.py --data data --model ViT-L-14 --weights weights/vit_l_14-laion400m_e32-3d133497.pt --out feats/clip_l14.npz
python model.py --data data --feats feats --cv --out .          # CV table + submission CSVs
```

The zips can be extracted anywhere under `data/`; images are found by file name, so the 48 test images inside
`images/validation/` and the 48 inside the separate test-set zip are both picked up.

## 3. Data

| File | Contents |
|---|---|
| `training.csv` | 424 images with `Image, Age` |
| `test.csv` | 96 images (48 in `images/validation/`, 48 in the separate test-set zip) |
| images | 640×640 RGB JPEG portraits, metadata scrubbed (all EXIF/XMP dates set to 2000-01-01) |

The training ages take only **26 distinct values** (4, 7, 10, 14, 17, 20, 25, 28, 34, 37, 43, 46, 51, 55, 58, 61, 64, 69, 72, 77, 82, 85, 90, 93, 97, 103),
with 13 to 19 images each. Images are mostly centred head-and-shoulders portraits; some are tight close-ups where the face fills the frame.

The data and pretrained weights are not committed (see `.gitignore`).

## 4. Method

```mermaid
flowchart LR
    A[640x640 portrait] --> V[3 views: full, mirror, face crop]
    V --> B16[CLIP ViT-B/16<br/>LAION-400M]
    V --> L14[CLIP ViT-L/14<br/>LAION-400M]
    B16 --> S1[RBF-SVR on views<br/>log-age]
    B16 --> R1[Ridge on views]
    B16 --> Z1[Zero-shot age prompts]
    L14 --> S2[RBF-SVR on views<br/>log-age]
    L14 --> R2[Ridge on views]
    L14 --> Z2[Zero-shot age prompts]
    S1 & R1 & Z1 & S2 & R2 & Z2 --> BL[Non-negative stacking blend<br/>fit on out-of-fold predictions]
    BL --> SN[Snap to nearest of 26 prompt ages]
    SN --> OUT[submission.csv]
```

### 4.1 Features: CLIP embeddings (`extract_clip.py`)
- **Backbones:** OpenCLIP ViT-B/16 and ViT-L/14 trained on LAION-400M (epoch 32). CLIP was trained on web image–caption
  pairs, so its embedding space already encodes visual age cues (wrinkles, hair colour, skin texture, proportions), and the
  images here are themselves made by a text-to-image model conditioned on captions much like CLIP's training data.
- **Three views per image:** full frame, horizontal mirror, and a central 75% crop shifted upward to focus on the face.
  Each view is embedded separately and L2-normalised.
- **Zero-shot age signal:** text embeddings for *"a photo of a {age} year old person."* (plus two other templates) for
  ages 1–110. The softmax over image–text similarities gives a probability for each age, and its expectation is used as a feature.

### 4.2 Level-1 regressors (`model.py`)
| Model | Description |
|---|---|
| `*_svr_views` | RBF SVR (C=10, γ=1, ε=0.03) on the **unit-norm** embeddings. All 3 views of a training image are used as separate samples (3× data); at prediction time the 3 view predictions are averaged. |
| `*_ridge_views` | Standardised ridge regression on the same view-augmented data, a linear counterpart to the SVR. |
| `*_zeroshot` | The CLIP zero-shot expected age (no training). |

All targets are **log(age)**. Perceived ageing is roughly multiplicative (4 vs 7 is a big visual difference, 90 vs 93 a small one),
so log space makes the residuals more uniform across the range.

### 4.3 Stacking blend
Level-1 out-of-fold predictions (5-fold, averaged over 5 seeds) are combined with **non-negative least squares** plus an intercept in log space.
Non-negativity keeps the blend from overfitting with large opposing weights on only 424 samples. The final weights:

| b16_svr | b16_zeroshot | l14_svr | l14_zeroshot | l14_ridge | b16_ridge | intercept |
|---|---|---|---|---|---|---|
| 0.576 | 0.151 | 0.218 | 0.028 | 0.015 | 0.000 | 0.040 |

### 4.4 Snapping to prompt ages
The dataset was generated from a fixed list of 26 prompt ages, so each blended prediction is replaced with the nearest of those ages.
In nested CV this lowers MAE from 3.91 to 3.67 and gives an exact hit 39% of the time. It raises RMSE slightly (5.33 → 5.39), so
`submission_continuous.csv` (unsnapped, rounded) is also provided in case the leaderboard metric is RMSE.

### 4.5 Validation protocol
Scores come from **nested** cross-validation: the outer 5-fold split (stratified by age, repeated 3 times) holds out the evaluation fold,
and the blend weights are learned only from inner out-of-fold predictions on the outer training part. No test image or test-fold label
is ever used for fitting or for picking blend weights. Hyperparameters were chosen with plain 5-fold CV on the training set (Section 5).

## 5. Experiments and ablations

Full output: [`cv_results.txt`](cv_results.txt). MAE in years, lower is better.

**Final pipeline components (nested 5-fold CV × 3 repeats):**

| Model | MAE | RMSE |
|---|---|---|
| InsightFace pretrained age estimator (no training) | 12.45 | |
| CLIP ViT-L/14 zero-shot | 9.04 | |
| CLIP ViT-B/16 zero-shot | 8.79 | |
| InsightFace features + ArcFace embedding → SVR | 7.88 | |
| ViT-L/14 ridge (views) | 4.78 | |
| ViT-B/16 ridge (views) | 4.82 | |
| ViT-L/14 RBF-SVR (views) | 4.13 | |
| ViT-B/16 RBF-SVR (views) | 3.97 | |
| **Stacked blend** | **3.91** | **5.33** |
| **Stacked blend + snap (submitted)** | **3.67** | 5.39 |

**Development steps (ViT-B/16 unless noted; 5-fold CV, 2–3 repeats):**

| Change | MAE |
|---|---|
| Ridge on standardised mean-of-views embedding | 4.89 |
| SVR on standardised mean-of-views embedding | 4.44 |
| + concatenating InsightFace age / gender / box features and zero-shot age | 4.46 (no gain) |
| SVR trained on **each view as a sample** (view augmentation), standardised | 4.19 |
| SVR on **unit-norm** (unstandardised) embeddings, γ=1: RBF on the hypersphere | 3.97 |
| γ = 0.5 / 0.75 / 1.5 / 2 / 4 | 4.05 / 4.01 / 3.99 / 4.05 / 5.32 |
| log-age target vs raw-age target (γ=1) | 4.01 vs 4.34 |
| ViT-L/14 alone (same settings) | 4.13 |
| Blend of ViT-B/16 models only | 3.95 (3.72 snapped) |
| Blend of ViT-B/16 + ViT-L/14 models | **3.91 (3.67 snapped)** |

**What did not help:**
- **Face-specific models** (`extract_face.py`). InsightFace `buffalo_l` (SCRFD detector, gender-age head, ArcFace R50 embedding,
  106 landmarks). The off-the-shelf age head is trained on real photos and is far off on these generated faces (MAE 12.45). Once the CLIP models
  are in the blend, the face models get **zero weight** (see the second table in `cv_results.txt`), so they are left out of the final
  pipeline. A detector issue was fixed along the way: 45 tight close-ups had no detection because the face filled the frame, and padding the
  image 40% per side before detection recovered all of them.
- **Standardising** CLIP features before the RBF kernel (4.19 vs 3.97). CLIP embeddings are meant to be compared by cosine similarity,
  and on unit-norm vectors the RBF kernel is a function of cosine similarity.
- **Bigger backbone alone:** ViT-L/14 was slightly worse than ViT-B/16 by itself, but it adds complementary signal in the blend.

## 6. Repository structure

| File | Purpose |
|---|---|
| `age_estimation_colab.ipynb` | Self-contained Colab notebook: upload zips → `submission.csv` |
| `run_all.sh` | Command-line reproduction of everything |
| `requirements.txt` | Python dependencies |
| `data.py` | Finds the CSVs and images under `data/` regardless of zip layout |
| `download_weights.py` | Downloads the OpenCLIP checkpoints from GitHub releases and checks their SHA-256 |
| `extract_clip.py` | 3-view CLIP embeddings + zero-shot text embeddings |
| `model.py` | Level-1 models, NNLS stacking, nested CV, submission writer |
| `extract_face.py` | InsightFace feature experiment (ablation only, not in the final pipeline) |
| `cv_results.txt` | Nested-CV ablation output |
| `submission.csv` | Submitted file (snapped to prompt ages) |
| `submission_continuous.csv` | Unsnapped alternative |

## 7. Reproducibility notes
- **Fixed seeds** for every CV split (`random_state` 0–2 for the outer folds, 100+seed for the inner folds); SVR and ridge are deterministic.
- **Pinned weights:** the checkpoints are fetched from the OpenCLIP GitHub release and checked against the SHA-256 prefix in their file names
  (this guards against truncated downloads).
- **Verified:** starting from only the two zips, the notebook produces a byte-identical `submission.csv`, and so does `model.py`
  on the extracted features. Re-extracting features with either the notebook or `extract_clip.py` gives the same embeddings
  (cosine similarity 1.000000 to the originals).
- GPU and CPU float arithmetic can differ in the last digits. In principle this could move a prediction that sits exactly between two prompt
  ages, but no such change was seen in testing.
- Tested with Python 3.13, torch 2.15, open_clip_torch 4.2.2, scikit-learn 1.9.1.

## 8. Limitations and possible improvements
- Only 424 training images: a fine-tuned backbone would likely overfit, which is why frozen embeddings plus kernel regression were used.
- Partial fine-tuning (e.g. LoRA on the last CLIP blocks), larger CLIP models (ViT-H/14, EVA-CLIP) or more augmentation views could help.
- Ordinal or classification heads over the 26 known ages could exploit the discrete label set more directly than regression + snapping.

## 9. References
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), ICML 2021.
- Cherti et al., *Reproducible scaling laws for contrastive language-image learning* (OpenCLIP), CVPR 2023. Weights: [mlfoundations/open_clip](https://github.com/mlfoundations/open_clip).
- Schuhmann et al., *LAION-400M*, 2021.
- Deng et al., *ArcFace*, CVPR 2019; Guo et al., *SCRFD*, 2021. Models: [deepinsight/insightface](https://github.com/deepinsight/insightface).
- Pedregosa et al., *scikit-learn*, JMLR 2011.
