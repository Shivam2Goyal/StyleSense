# StyleSense — Outfit Compatibility & Harmony Scorer

> A Computer Vision + Deep Learning pipeline that scores how well two garments go together, on a **0–100% harmony scale**.

StyleSense fuses **deterministic CV mathematics** (colour theory, texture, silhouette) with **latent semantic embeddings from Fashion-CLIP** to produce a single, interpretable compatibility score for any pair of clothing items.

---

## What It Does

Given two garment images, StyleSense:

1. **Segments** each item using GrabCut + GMM to isolate the garment from its background.
2. **Extracts** three types of explicit features — dominant colour palette (CIE L\*a\*b\* + K-Means), Gabor-filter texture signature, and HOG silhouette descriptor.
3. **Encodes** each item as a 512-dim Fashion-CLIP embedding capturing high-level style semantics.
4. **Classifies** the fused pairwise feature vector with a trained SVM or MLP.
5. **Blends** the ML probability with a deterministic colour harmony score (complementary, analogous, triadic, etc.).
6. Returns a `HarmonyResult` with the final score, a verdict label, and full diagnostics.

```
Raw Image ──► GrabCut Segmentation ──► Explicit CV Features ─────────────────────┐
                                        (Colour · Texture · HOG Shape)           │
                                                                                 ├──► SVM / MLP ──► Harmony %
Raw Image ────────────────────────► Fashion-CLIP Encoder ──► Latent Embeddings ──┘
                                                                                 │
                                      Colour Rule Engine ──► Rule Score ─────────┘
                                      (complementary, analogous, triadic …)

Final score = 0.85 × ML_score  +  0.15 × colour_rule_score
```

---

## Results (MLP on Maryland Polyvore Test Set — 3,944 pairs)

| Metric | Score |
|---|---|
| Accuracy | **66.9 %** |
| ROC-AUC | **0.721** |
| Average Precision | **0.659** |
| Harmony score range | 0.06 % – 97.0 % |
| Mean inference latency | ~76 ms / pair |

---

## Project Structure

```
Style-sense/
├── configs/
│   └── config.yaml              ← all hyper-parameters in one place
├── data/
│   └── polyvore/                ← Maryland Polyvore dataset (not committed)
│       ├── images/
│       ├── train_pairs.json
│       ├── val_pairs.json
│       ├── test_pairs.json
│       └── categories.json
├── outputs/
│   ├── checkpoints/             ← saved model weights (.pt / .pkl)
│   ├── features/                ← HDF5 feature caches
│   ├── logs/                    ← rotating log files
│   └── results/                 ← timestamped JSON evaluation reports + plots
├── scripts/
│   ├── extract_features.py      ← pre-compute and cache all features
│   ├── train.py                 ← train SVM or MLP classifier
│   ├── evaluate.py              ← full metrics report on test/val split
│   ├── infer.py                 ← score a single pair or batch from JSON
│   └── visualize.py             ← generate evaluation plots / dashboard
├── src/
│   ├── features/
│   │   ├── color_harmony.py     ← CIE L*a*b* + K-Means dominant palette
│   │   ├── explicit_extractor.py← orchestrates colour + texture + HOG
│   │   ├── latent_extractor.py  ← Fashion-CLIP / CLIP image embeddings
│   │   ├── shape_descriptor.py  ← HOG silhouette descriptor
│   │   └── texture_analyzer.py  ← Gabor filter-bank texture signature
│   ├── fusion/
│   │   ├── color_rule_scorer.py ← deterministic harmony rules engine
│   │   ├── harmony_scorer.py    ← full pipeline orchestrator → HarmonyResult
│   │   └── pairwise_scorer.py   ← Euclidean + Cosine → pairwise feature vector
│   ├── models/
│   │   ├── mlp_classifier.py    ← PyTorch MLP with BatchNorm, Dropout, early stopping
│   │   ├── model_factory.py     ← build_model(cfg) → SVM or MLP
│   │   └── svm_classifier.py    ← sklearn Pipeline: StandardScaler → PCA → SVC
│   ├── preprocessing/
│   │   └── segmenter.py         ← GrabCut + GMM background removal
│   └── utils/
│       ├── config_loader.py
│       ├── dataset_loader.py
│       ├── feature_cache.py     ← HDF5-backed feature cache
│       ├── image_io.py
│       └── logger.py
├── tests/
│   ├── conftest.py
│   ├── test_color_rules.py      ← all six harmony rule tests
│   ├── test_features.py
│   ├── test_fusion.py
│   ├── test_models.py
│   └── test_segmenter.py
├── requirements.txt
└── setup.py
```

---

## Dataset

**Maryland Polyvore (Cleaned)** — 20 fashion categories:

`Tops` · `Skirts` · `Pants` · `Outerwear` · `Dresses` · `Jumpsuits` · `Shoes` · `Bags` · `Earrings` · `Necklaces` · `Rings` · `Bracelets` · `Watches` · `Hats` · `Eyewear` · `Gloves` · `Legwear` · `Neckwear` · `Hairwear` · `Brooch`

The dataset is not included in this repository. Download it separately and point `configs/config.yaml` at your local copy (see **Configuration** below).

---

## Installation

**Python 3.9+ required.** A CUDA-capable GPU is strongly recommended for CLIP feature extraction.

```bash
# Clone the repository
git clone https://github.com/your-username/Style-sense.git
cd Style-sense

# Install in editable mode (includes dev dependencies)
pip install -e ".[dev]"
```

This installs all runtime and development dependencies and registers four CLI entry-points: `oc-extract`, `oc-train`, `oc-evaluate`, `oc-infer`.

---

## Configuration

All hyper-parameters live in `configs/config.yaml`. The only settings you **must** change before running are the dataset paths:

```yaml
paths:
  dataset_root:  "data/polyvore"          # root of your Maryland Polyvore copy
  images_dir:    "data/polyvore/images"   # flat folder of item images (item_id.jpg)
```

Notable configurable options:

| Section | Key | Default | Description |
|---|---|---|---|
| `clip` | `model_name` | `patrickjohncyh/fashion-clip` | Swap to `openai/clip-vit-base-patch32` for faster extraction |
| `clip` | `device` | `cuda` | Change to `cpu` if no GPU available |
| `model` | `type` | `mlp` | `mlp` or `svm` |
| `model.mlp` | `hidden_dims` | `[1024, 512, 256]` | MLP layer widths |
| `model.mlp` | `dropout` | `0.4` | Dropout probability |
| `model.mlp` | `epochs` | `80` | Max training epochs |

---

## Quick Start

```bash
# 1. Extract and cache all features (one-time, takes a while on first run)
python scripts/extract_features.py --split all

# 2. Train the compatibility classifier
python scripts/train.py --model mlp       # or --model svm

# 3. Evaluate on the held-out test split
python scripts/evaluate.py --split test

# 4. Score a single outfit pair
python scripts/infer.py --item1 shirt.jpg --item2 pants.jpg
```

---

## CLI Reference

### `scripts/extract_features.py`

Pre-computes and caches all explicit CV features and CLIP embeddings to HDF5 files under `outputs/features/`. Only needs to be run once per dataset.

```
python scripts/extract_features.py [--config PATH] [--split all|train|val|test]
                                    [--device cuda|cpu] [--dry_run]
```

### `scripts/train.py`

Loads cached features, builds pairwise vectors, fits a StandardScaler, and trains the classifier. Best checkpoint and scaler are saved to `outputs/checkpoints/`.

```
python scripts/train.py [--config PATH] [--model svm|mlp]
```

### `scripts/evaluate.py`

Runs a full metrics report (Accuracy, ROC-AUC, Average Precision, confusion matrix, harmony distribution) on the test or validation split. Saves a timestamped JSON to `outputs/results/`.

```
python scripts/evaluate.py [--config PATH] [--split test|val]
```

### `scripts/infer.py`

Scores a single garment pair or a batch from a JSON file.

```bash
# Single pair
python scripts/infer.py --item1 shirt.jpg --item2 pants.jpg

# Batch mode
python scripts/infer.py --pairs_json my_pairs.json --output results.json
```

---

## Example Output

```
┌─ Outfit Compatibility Scorer ──────────────────────────────┐
│  Item A : white_shirt.jpg                                   │
│  Item B : navy_chinos.jpg                                   │
│  ████████████████████████████████████░░░░░░░░░░░░░░░░░░░░ │
│  Harmony  :   73.4%  │  Verdict: Good Match                 │
│  ML prob  : 0.8012   │  Color rule: 0.4821                  │
│  CLIP cos : +0.7341  │  Eucl dist: 12.4823                  │
│  Dom.rule : analogous                                        │
│  Latency  : 284.3 ms                                        │
└─────────────────────────────────────────────────────────────┘
```

Verdict thresholds:

| Harmony % | Verdict |
|---|---|
| ≥ 85 | Excellent Match |
| ≥ 70 | Good Match |
| ≥ 50 | Moderate Match |
| ≥ 30 | Poor Match |
| < 30 | Incompatible |

---

## Running Tests

```bash
# Full test suite
pytest tests/ -v

# With coverage report
pytest tests/ --cov=src --cov-report=term-missing
```

| Test file | Coverage |
|---|---|
| `test_segmenter.py` | GrabCutSegmenter |
| `test_features.py` | ColorHarmonyExtractor, TextureAnalyzer, ShapeDescriptor |
| `test_color_rules.py` | ColorRuleScorer — all six harmony rules |
| `test_fusion.py` | PairwiseScorer |
| `test_models.py` | MLPCompatibilityClassifier, SVMCompatibilityClassifier |

---

## Tech Stack

| Component | Library |
|---|---|
| Background removal | OpenCV GrabCut + GMM |
| Colour analysis | scikit-image, CIE L\*a\*b\*, K-Means |
| Texture features | OpenCV Gabor filter bank |
| Shape features | scikit-image HOG |
| Semantic embeddings | Fashion-CLIP (`patrickjohncyh/fashion-clip`) via HuggingFace Transformers |
| ML classifier | PyTorch MLP / scikit-learn SVM (RBF kernel, PCA) |
| Feature cache | HDF5 via h5py |
| Config | PyYAML |
| Logging | Loguru |

---

## License

This project was developed as a Computer Vision course project. All original code is available under the MIT License.