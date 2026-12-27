# Bridging Domain Shifts and Detecting Anomalies in Urban Driving

> Semantic segmentation and **anomaly segmentation** for road scenes, comparing a pixel-based network (**ERFNet**) with a mask-based Vision Transformer (**EoMT**).
> Project for the *Fundamentals of AI, ML and DL* course, Politecnico di Torino (Group 23).

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white)
![Lightning](https://img.shields.io/badge/Lightning-2.5-792EE5?logo=lightning&logoColor=white)
![W&B](https://img.shields.io/badge/Weights_&_Biases-FFBE00?logo=weightsandbiases&logoColor=black)

**Authors:** Luca Datti, Maura Gallinari, Francesco Martino
**Full report:** [`report/report_eomt.pdf`](report/report_eomt.pdf)

## Overview

Segmentation models trained on a closed set of classes tend to label every unknown object (a lost cargo, an animal on the road) as one of the classes they know. This project studies how to detect such out-of-distribution objects, and how much the architecture matters.

We:

1. evaluate a pre-trained **ERFNet** as a low-latency, pixel-based baseline;
2. evaluate an **EoMT** (Encoder-only Mask Transformer, DINOv2 ViT backbone) pre-trained on **COCO** on the **Cityscapes** validation set, using a **COCO → Cityscapes class mapping**;
3. adapt EoMT to Cityscapes with a **three-stage progressive fine-tuning** protocol;
4. compare post-hoc anomaly scores (MSP, MaxLogit, Max Entropy, RbA, with temperature scaling) on five anomaly benchmarks.

The key observation is that EoMT separates *localisation* from *classification*: for an unknown object no mask is activated, so mask probabilities collapse towards zero. Scores such as Max Entropy and Rejected-by-All (RbA) exploit this collapse, which a pixel-wise softmax classifier cannot.

## Method

### COCO → Cityscapes class mapping
COCO has 133 panoptic classes, Cityscapes has 19. Only **25** COCO classes have a direct Cityscapes equivalent; the other 108 are mapped to `IGNORE_INDEX` (255) so they do not penalise the evaluation. The table lives in [`eomt/evaluation/mapping.py`](eomt/evaluation/mapping.py). Both models are evaluated with the same dataloader on the Cityscapes validation split.

### Three-stage progressive fine-tuning
Swapping the 133-class COCO head for a randomly initialised 19-class head and training everything at once would produce large gradients that damage the DINOv2 backbone. We therefore unfreeze the network step by step:

| Step | Config | Trainable part | Trainable params |
|------|--------|----------------|------------------|
| 1 | [`eomt_finetuning_step1.yaml`](eomt/configs/dinov2/coco/panoptic/eomt_finetuning_step1.yaml) | class head, mask head, queries, upscaling blocks | ~6.7M |
| 2 | [`eomt_finetuning_step2.yaml`](eomt/configs/dinov2/coco/panoptic/eomt_finetuning_step2.yaml) | step 1 + last 2 ViT blocks | ~20.9M |
| 3 | [`eomt_finetuning_step3.yaml`](eomt/configs/dinov2/coco/panoptic/eomt_finetuning_step3.yaml) | whole network, lower learning rate (5e-5) | ~93.6M |

The freezing logic is in [`eomt/callbacks/freeze.py`](eomt/callbacks/freeze.py). Each step runs for 10 epochs at 640×640 in mixed precision, with gradient accumulation and Weights & Biases logging.

### Anomaly scores
For ERFNet (per-pixel logits `z`, softmax probabilities `p`): **MSP** `1 - max p`, **MaxLogit** `1 - max z`, **Max Entropy** `-Σ p log p`.

For EoMT, pseudo-probabilities are obtained by combining mask sigmoids with class softmax:

- **MSP**, **MaxLogit**, **Max Entropy** are adapted to these pseudo-probabilities.
- **RbA** sums, over all queries, the log of the probability that the pixel is rejected by every query. The rejection probability is clamped to `[1e-7, 1]` to avoid `-inf`/`NaN` in half precision.
- **Temperature scaling** divides the logits by `T` before the softmax used by MSP; larger `T` softens over-confident predictions.

Anomaly maps are produced with a sliding window at the native image resolution. Metrics: **AUPRC** and **FPR@95%TPR**.

## Results

### Semantic segmentation (Cityscapes validation, mIoU)

| Model | mIoU (%) |
|-------|---------:|
| EoMT, COCO pre-trained, zero-shot (with class mapping) | 55.1 |
| Fine-tuning step 1 (head only) | 72.7 |
| Fine-tuning step 2 (head + 2 ViT blocks) | 75.8 |
| Fine-tuning step 3 (full model) | 78.8 |
| EoMT trained natively on Cityscapes (reference) | **81.7** |

Progressive fine-tuning gains **+23.7 mIoU** over the zero-shot baseline.

![Qualitative comparison](docs/images/qualitative_comparison.png)

*Top: panoptic prediction of the COCO-trained EoMT. Bottom: semantic prediction of the Cityscapes-trained EoMT. Columns: input, prediction, target.*

### Anomaly segmentation

Datasets: SMIYC RoadAnomaly21 (RA-21), SMIYC RoadObstacle21 (RO-21), Fishyscapes Lost&Found (FS L&F), Fishyscapes Static (FS Static) and RoadAnomaly. Best result per architecture in bold.

![Anomaly segmentation results](docs/images/anomaly_results_table.png)

What the numbers show:

- **Pixel-based models struggle.** ERFNet reaches at most 38.3% AUPRC (MaxLogit on RA-21) and has low AUPRC on the other benchmarks.
- **Max Entropy** is the strongest general scorer for the Cityscapes EoMT (e.g. 94.27% AUPRC on RO-21, 74.16% on RoadAnomaly), while **RbA** is best on FS Static (59.55% AUPRC) and on FS L&F FPR95 (12.44%).
- **Fine-tuning** improves most benchmarks over the natively trained model (for example FS Static 58.2 → 84.8 AUPRC with MSP) and RbA reaches 87.44% AUPRC / 6.05% FPR95 on FS Static. On RoadAnomaly, however, the natively trained model remains better (about 71 vs 45 AUPRC with MSP).
- **Temperature scaling** (`T = 2.0`) on the fine-tuned model lowers FPR95 on RA-21 from 76.32% to 25.66% and raises AUPRC from 71.02% to 74.93%.
- The COCO zero-shot EoMT performs poorly on RO-21, FS L&F and FS Static (below 5% AUPRC), reflecting the large gap between COCO and urban driving scenes.

![MSP vs temperature](docs/images/temperature_scaling_msp.png)

*AUPRC of MSP for different temperatures.*

See the [report](report/report_eomt.pdf) for the full discussion.

## Pre-trained checkpoints

The checkpoints of the three fine-tuning steps are attached to the
[**v1.0.0_checkpoints** release](https://github.com/mouvzee/MaskArchitectureAnomaly_Project2026/releases/tag/v1.0.0_checkpoints) as zip archives containing PyTorch Lightning `.ckpt` files:

| Archive | Checkpoint | Description | Size |
|---------|------------|-------------|-----:|
| `step1_best.zip` | `step1_best.ckpt` | Step 1: head only | 379 MB |
| `step2_best.zip` | `step2_best.ckpt` | Step 2: head + last 2 ViT blocks | 479 MB |
| `step3_best.zip` | `step3_best.ckpt` | Step 3: full fine-tuned model (best overall) | 987 MB |

Download and unzip them into a `checkpoints/` directory at the root of the repository:

```bash
mkdir -p checkpoints && cd checkpoints
# download step1_best.zip, step2_best.zip, step3_best.zip from the release page, then:
unzip step1_best.zip && unzip step2_best.zip && unzip step3_best.zip
```

The ERFNet baseline weights are in [`trained_models/`](trained_models). The natively Cityscapes-trained EoMT used as reference is provided by the course instructor (see [`eomt/README.md`](eomt/README.md)).

## Repository structure

```
.
├── eval/                      # ERFNet baseline + anomaly evaluation
│   ├── evalAnomaly.py         # anomaly evaluation for ERFNet
│   └── evalAnomalyEOMT.py     # anomaly evaluation for EoMT (MSP, MaxLogit, Max Entropy, RbA, temperatures)
├── eomt/                      # EoMT code (from the original authors), extended with:
│   ├── callbacks/freeze.py    # freezing strategies for progressive fine-tuning
│   ├── configs/dinov2/coco/panoptic/eomt_finetuning_step{1,2,3}.yaml
│   ├── evaluation/            # mIoU evaluation + COCO→Cityscapes mapping
│   └── inference.ipynb        # example notebook
├── trained_models/            # ERFNet baseline weights
├── checkpoints/               # EoMT fine-tuned checkpoints (download from the release, not tracked)
├── docs/images/               # figures used in this README
└── report/report_eomt.pdf     # project report
```

## Getting started

### 1. Environment

```bash
conda create -n eomt python==3.13.2
conda activate eomt
pip install -r eomt/requirements.txt
pip install scikit-learn ood-metrics      # needed by the anomaly evaluation
wandb login                               # optional, used for training logs
```

### 2. Data

- **Cityscapes** (`leftImg8bit` and `gtFine` zip files; no need to unzip): <https://www.cityscapes-dataset.com/>
- **Anomaly benchmarks** (RoadAnomaly, RoadAnomaly21, RoadObstacle21, Fishyscapes L&F and Static): the validation sets provided with the course material.

> The label remapping in `evalAnomalyEOMT.py` is chosen from the dataset path, so keep the original folder names (`RoadAnomaly…`, `LostAndFound…`, …).

### 3. Evaluate semantic segmentation (mIoU)

Run from inside `eomt/`:

```bash
cd eomt
python evaluation/run_eval.py \
    --config      configs/dinov2/coco/panoptic/eomt_base_640_2x.yaml \
    --data        /path/to/coco \
    --ckpt        /path/to/eomt_coco.bin \
    --city-config configs/dinov2/cityscapes/semantic/eomt_base_640.yaml \
    --city-ckpt   /path/to/eomt_cityscapes.bin \
    --city-data   /path/to/cityscapes \
    --coco-model
```

For a fine-tuned checkpoint use `--ckpt ../checkpoints/step3_best.ckpt` (Lightning `.ckpt` files are supported). Drop `--coco-model` to evaluate a model that already uses Cityscapes classes. To evaluate one of our fine-tuned checkpoints, pass `configs/dinov2/coco/panoptic/eomt_finetuning_step3.yaml` as `--config` (it uses 200 queries, unlike the 100 of `eomt_base_640.yaml`). More details in [`eomt/evaluation/README.md`](eomt/evaluation/README.md).

### 4. Fine-tune EoMT on Cityscapes

Each step starts from the previous one. Adjust the checkpoint `dirpath` entries in the YAML files, which currently point to `/content/ckpts/stepN` (Google Colab). The configs use gradient accumulation (`accumulate_grad_batches: 4`), so `--data.batch_size 4` gives an effective batch size of 16.

> **About `--model.load_ckpt_class_head`:** it must be `False` only in **step 1**, where the COCO class head (133 classes) is discarded and a new 19-class head is created. When you resume from weights that already have the Cityscapes head (step 1 → 2, step 2 → 3, or any of our released checkpoints), set it to **`True`** so that *all* weights, including the class head, are reloaded. If it stays `False`, the trained class head is dropped and re-initialised from scratch.

```bash
cd eomt

# Step 1: head only (new 19-class head, so the COCO class head is not loaded)
python3 main.py fit -c configs/dinov2/coco/panoptic/eomt_finetuning_step1.yaml \
    --data.path /path/to/cityscapes --data.batch_size 4 \
    --model.ckpt_path /path/to/eomt_coco.bin --model.load_ckpt_class_head False

# Step 2: + last 2 ViT blocks
python3 main.py fit -c configs/dinov2/coco/panoptic/eomt_finetuning_step2.yaml \
    --data.path /path/to/cityscapes --data.batch_size 4 \
    --model.ckpt_path ../checkpoints/step1_best.ckpt --model.load_ckpt_class_head True

# Step 3: full model
python3 main.py fit -c configs/dinov2/coco/panoptic/eomt_finetuning_step3.yaml \
    --data.path /path/to/cityscapes --data.batch_size 4 \
    --model.ckpt_path ../checkpoints/step2_best.ckpt --model.load_ckpt_class_head True
```

### 5. Evaluate anomaly segmentation

**ERFNet baseline**

```bash
cd eval
python evalAnomaly.py --input '/path/to/RoadAnomaly21/images/*.png'
```

**EoMT** (from the repository root):

```python
import sys
sys.path.insert(0, "eomt")
sys.path.insert(0, "eval")

from evaluation import load_config, load_model_and_data
from evalAnomalyEOMT import evaluate_anomaly_eomt

# Config must match the checkpoint:
#   natively Cityscapes-trained EoMT -> configs/dinov2/cityscapes/semantic/eomt_base_640.yaml (100 queries)
#   our fine-tuned checkpoints       -> configs/dinov2/coco/panoptic/eomt_finetuning_step3.yaml (200 queries)
config = load_config("eomt/configs/dinov2/coco/panoptic/eomt_finetuning_step3.yaml")
model, data = load_model_and_data(config, "/path/to/cityscapes", "checkpoints/step3_best.ckpt", device=0)

evaluate_anomaly_eomt(
    model=model,
    data=data,
    images_dir="/path/to/RoadAnomaly21/images",
    gt_dir="/path/to/RoadAnomaly21/labels_masks",
    device="cuda:0",
)
```

The function prints AUPRC and FPR95 for MSP (several temperatures and the best one), MaxLogit, Max Entropy and RbA. A CUDA GPU is required.

A Colab notebook with the full pipeline is also linked in [`eval/README.md`](eval/README.md).

## Acknowledgments

- Starting code and project description by the course instructors (this repository is a fork of the course template).
- [EoMT](https://github.com/tue-mps/eomt): *Your ViT is Secretly an Image Segmentation Model*, Kerssies et al., 2025 (MIT License, see [`eomt/LICENSE`](eomt/LICENSE)).
- [ERFNet](https://github.com/Eromera/erfnet_pytorch): Romera et al., 2018.
- [RbA](https://arxiv.org/abs/2211.14293): *Segmenting Unknown Regions Rejected by All*, Nayal et al., ICCV 2023.
- Datasets: [Cityscapes](https://www.cityscapes-dataset.com/), [COCO](https://cocodataset.org/), [SegmentMeIfYouCan](https://segmentmeifyoucan.com/), [Fishyscapes](https://fishyscapes.com/).

Generative AI was used only as technical support for programming, as declared in the report.
