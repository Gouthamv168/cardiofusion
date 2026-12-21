# CardioFusion — ECG Cardiac Abnormality Classification

A dual-stream deep learning model that classifies ECG images into five
cardiac conditions, combining an EfficientNet CNN with CBAM attention
and a Vision Transformer encoder.

> **Honest status of this repository**
>
> This is a **fresh reimplementation** of CardioFusion, written from the
> published architecture description of the original project. The
> original code was not available when this repository was created, so
> implementation details and hyperparameters here are clean-room
> interpretations, not recovered originals.
>
> The original project (co-authored by a 3-member team; paper accepted
> at the ICSIE 2026 international conference) **reported** 92% accuracy,
> 89% precision, 91% recall and 90% F1-score on the MIT-BIH Arrhythmia
> Database. **Those figures have not been reproduced by this code
> yet** — this repository contains no dataset and no trained weights,
> and no training run has been performed with it so far. Treat the
> numbers below as the original project's reported results, and any
> future results from this code as separate until measured and recorded
> here.

## Architecture

```
                        ECG image (224×224)
                       /                    \
        CNN stream    /                      \   ViT stream
  EfficientNet-B0 ──► CBAM attention          Patch embedding (32×32)
        │             (channel + spatial)           │
        └──► global pool ──► projection       ViT encoder ──► projection
                       \                    /
                        concat ──► fusion MLP (Parametric Mish)
                                   │
                    Sparse adaptive classifier
              (learnable per-class gate + temperature)
                                   │
                          5 class logits
```

- **CNN stream** — EfficientNet-B0 (torchvision, ImageNet-pretrained by
  default) with a Convolutional Block Attention Module (CBAM) on its
  feature map. If torchvision or the pretrained weights are unavailable,
  the code falls back to a small built-in CNN and reports that it did so
  (`model.backbone_name`); fallback results are not comparable to the
  EfficientNet configuration.
- **ViT stream** — a deliberately small Vision Transformer encoder
  (patch embedding, class token, 3 encoder layers by default) for
  global context. ECG image datasets are usually modest, so a large ViT
  would overfit quickly.
- **Custom activations** — Parametric Mish (Mish with a learnable slope)
  and AELU (ELU with a learnable negative-branch scale), as described
  for the original project. Both initialise to their standard
  counterparts.
- **Entropy-regularised sparse classifier** — the classification head
  has a learnable per-class gate and temperature. Training minimises
  cross-entropy plus a predictive-entropy penalty (encouraging sharper
  decision boundaries) and an L1 penalty on the gate (encouraging
  sparse class responses). See `cardiofusion/losses.py`.

## Original project's reported results

Reported for the original CardioFusion on the MIT-BIH Arrhythmia
Database (not reproduced by this reimplementation — see status note):

| Metric    | Reported |
|-----------|----------|
| Accuracy  | 92%      |
| Precision | 89%      |
| Recall    | 91%      |
| F1-score  | 90%      |

The original work also reported outperforming GRU, LSTM and Tabular
Attention-based baselines. Reproducing and verifying these numbers with
this code — with a documented, patient-wise data split — is the main
open task for this repository.

## Repository structure

```
cardiofusion/
├── cardiofusion/          # model package
│   ├── activations.py     # Parametric Mish, AELU
│   ├── attention.py       # CBAM (channel + spatial attention)
│   ├── config.py          # model/training configuration (no torch dep)
│   ├── data.py            # image-folder dataset, transforms, splitting
│   ├── engine.py          # train/evaluate loops
│   ├── losses.py          # entropy-regularised sparse loss
│   ├── metrics.py         # accuracy / macro P, R, F1 (no torch dep)
│   ├── model.py           # dual-stream CardioFusion model
│   └── vit.py             # small Vision Transformer encoder
├── train.py               # training script (checkpointing, metrics)
├── predict.py             # single-image inference
├── tests/                 # unit tests (torch tests skip if absent)
├── requirements.txt
├── LICENSE-TODO.md        # licence not yet chosen — decision needed
└── README.md
```

## Setup

Requires Python 3.10+ and PyTorch.

```bash
git clone https://github.com/Gouthamv168/cardiofusion.git
cd cardiofusion
python -m venv .venv && source .venv/bin/activate
# For GPU, install the torch/torchvision build matching your CUDA
# version first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

## Preparing data

No dataset is included. To train, prepare ECG **images** in class
folders — either pre-split or as a single folder that the training
script splits (stratified) for you:

```
data/ecg_images/          # or: data/train/<class>/..., data/val/<class>/...
├── <class_1>/*.png
├── <class_2>/*.png
├── <class_3>/*.png
├── <class_4>/*.png
└── <class_5>/*.png
```

Class names are taken from the folder names and stored in the
checkpoint. The original project's exact five label names were not
available for this reimplementation — use the label scheme from your
own data preparation (for MIT-BIH beats, a common choice is the AAMI
grouping, often folder-named `N, S, V, F, Q`, but confirm against your
source data).

Suggested route from MIT-BIH:

1. Obtain the MIT-BIH Arrhythmia Database from
   [PhysioNet](https://physionet.org/content/mitdb/) and follow its
   terms of use. Do not commit the data to this repository.
2. Segment annotated beats and render each beat (or a short window
   around it) as an image, consistently scaled, one folder per class.
3. **Split by patient/record, not by beat.** Beats from the same
   recording are near-duplicates; a random beat-level split leaks them
   across train/validation and inflates scores. Create `train/` and
   `val/` folders yourself for a patient-wise split.
4. Expect heavy class imbalance (normal beats dominate). Consider
   class weighting, resampling, or focal-style losses, and judge the
   model by macro-F1 / per-class recall, not accuracy alone.

## Training

```bash
# Automatic stratified split from a single class-folder dataset
python train.py --data-dir data/ecg_images --epochs 30 --batch-size 32

# Pre-split dataset (recommended: patient-wise split, see above)
python train.py --data-dir data --epochs 30
```

Useful options: `--num-classes`, `--image-size`, `--learning-rate`,
`--entropy-weight`, `--sparsity-weight`, `--no-pretrained`, `--resume`.
Each epoch prints train loss/accuracy and validation loss with accuracy
and macro precision/recall/F1. The best checkpoint (by validation
macro-F1) and the last checkpoint are saved to `checkpoints/`, along
with `history.json`.

## Inference

```bash
python predict.py --checkpoint checkpoints/best.pt --image path/to/ecg.png
```

Prints the top-3 predicted classes with probabilities. A checkpoint
from `train.py` is required — no pretrained weights are bundled.

> ⚠️ Research/education use only. This is not a medical device and its
> output must not be used for diagnosis or clinical decisions.

## Tests

```bash
python -m unittest discover -s tests -v
```

Configuration and metric tests run without PyTorch; model/activation
smoke tests run when PyTorch is installed and skip otherwise.

## Roadmap / TODO

- [ ] Choose a licence (see `LICENSE-TODO.md`) — check with the
      original co-authors first.
- [ ] Confirm the original five class labels and add the paper citation
      (title/authors/venue details) once available.
- [ ] Prepare a documented, patient-wise MIT-BIH image dataset and run
      the first training; record measured results here, separately from
      the original project's reported figures.
- [ ] Add class-imbalance handling options (class weights / resampling).
- [ ] Compare against GRU/LSTM baselines under the same split.

## Author

Goutham Ratheesh — [GitHub](https://github.com/Gouthamv168) ·
[LinkedIn](https://linkedin.com/in/goutham-v-06b494354)

Original CardioFusion project: co-authored by a 3-member team under
faculty guidance; paper accepted at ICSIE 2026.
