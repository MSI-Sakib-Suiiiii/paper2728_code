# Leakage-aware benchmarking and block pruning on BananaLSD

Code, split files and fold scores for the paper "Leakage-Aware Benchmarking and Block Pruning of Lightweight Vision Transformers for Banana Leaf Disease Classification".

All files are in one folder. The images are not copied here, see [Data](#data).

## Code

| File | What it does |
|---|---|
| `bananalsd_benchmark.py` | Five-model benchmark with stratified 5-fold cross-validation (Tables III, IV and V) |
| `deit_block_pruning.py` | DeiT-S block-pruning study: 8 configurations x 3 seeds x 5 folds (Table VI) |
| `macs_energy_table.py` | Parameters, MACs and the MAC-based energy estimate of the five transformers |
| `reviewer_runs.ipynb` | Image manifest, splits, CPU latency, group-preserving split and corrected statistics |
| `cnn_baselines.ipynb` | MobileNetV3-Large and EfficientNet-B0 baselines, with the learning rate chosen on validation images |

## Data files

| File | Rows | What it holds |
|---|---|---|
| `image_manifest.csv` | 937 | Every original image: class, MD5, pHash, duplicate group, duplicate type, and whether it was retained (891) or removed (46) |
| `split_indices.csv` | 13,365 | Train, validation and test images of the cleaned set for every seed and fold |
| `versions.json` | | Software and hardware of the added runs |

## Result files

| File | Rows | What it holds | Used in |
|---|---|---|---|
| `benchmark_folds.csv` | 100 | Fold scores of the five transformers for one of the two repeats: cleaned set with seeds 42, 43 and 44, original set with seed 42 | Tables III and V |
| `pruning_run1_folds.csv` | 120 | Fold scores of the first pruning run | Table VI, F1 |
| `pruning_run2_folds.csv` | 120 | Fold scores of the second pruning run, same seeds and splits | Table VI, second-run F1 |
| `cnn_folds.csv` | 30 | Fold scores of the two CNN baselines | Table III |
| `cnn_lr_search.csv` | 40 | Learning-rate search for the CNNs: four values, seed 42 | Section III-B |
| `cnn_folds_untuned.csv` | 30 | First CNN run with the transformer settings unchanged. Both CNNs were undertrained, so the paper does not use these scores | Not used |
| `cpu_latency.csv` | 10 | CPU latency with 1 and 4 threads, with the spread | Table III, Section IV-D |
| `groupsplit_folds.csv` | 60 | Plain split against a split that keeps duplicate groups together, for DeiT-S and MobileViT-S | Section IV-B |

`F1` is macro F1. In `benchmark_folds.csv`, `SwinTransformer` is Swin-T, `DeiT` is DeiT-S, `TinyViT` is TinyViT-21M, `MobileViT` is MobileViT-S and `EfficientFormer` is EfficientFormer-L1.

## Data

BananaLSD, Arman et al., Data in Brief 50, 109608 (2023), https://doi.org/10.17632/9tb7k297ff.1. We use only the original images (`OriginalSet`), not the augmented set.

To rebuild the cleaned set of 891 images, copy every image marked `retained` in the manifest:

```python
import csv, shutil
from pathlib import Path

src = Path("OriginalSet")         # holds cordana/ healthy/ pestalotiopsis/ sigatoka/
dst = Path("OriginalSet_dedup")

for row in csv.DictReader(open("image_manifest.csv")):
    if row["status"] == "retained":
        (dst / row["class"]).mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / row["class"] / row["file"], dst / row["class"] / row["file"])
```

## How to run

The runs were made on Kaggle with a GPU.

1. Install the packages: `pip install torch torchvision timm scikit-learn pandas openpyxl numpy pillow`
2. Benchmark: set `DATA_DIR` and `SEED` (42, 43, 44) at the top of `bananalsd_benchmark.py`, then run `python bananalsd_benchmark.py`
3. Pruning: set `DATA_DIR` to the cleaned set in `deit_block_pruning.py`, then run `python deit_block_pruning.py`. It runs all three seeds
4. MACs and energy: `python macs_energy_table.py`. It needs no dataset and no GPU
5. Open the two notebooks on Kaggle and set the folders in the first code cell

The scripts write Excel files, and the fold scores here come from those files. Two notebook outputs were renamed: `cnn_baselines.ipynb` writes `cnn_fair_folds.csv` (here `cnn_folds.csv`) and `cnn_fair_search.csv` (here `cnn_lr_search.csv`). `cnn_folds_untuned.csv` is the `cnn_folds.csv` that part C of `reviewer_runs.ipynb` writes.

## Notes

- **Versions.** `versions.json` was logged during the added runs. The saved benchmark notebook shows the same package versions in its original environment. The two pruning runs did not log their versions. The saved copy of the second run shows Python 3.13.15, and we cannot confirm the rest.
- **Repeated runs.** GPU training is not fully deterministic, so a new run can differ slightly from these scores.
- **Pillow.** New Pillow versions refuse `ImageOps.posterize` with 0 bits, which RandAugment can ask for. `reviewer_runs.ipynb` contains a small fix that keeps the old behaviour. Add it to the two training scripts if they stop with "bits must be between or equal to 1 and 8".
