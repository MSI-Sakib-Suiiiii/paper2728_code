# Leakage-aware benchmarking and block pruning on BananaLSD

Code and split files for the paper "Leakage-Aware Benchmarking and Block Pruning of Lightweight Vision Transformers for Banana Leaf Disease Classification".

| File | What it does |
|---|---|
| `bananalsd_benchmark.py` | Five-model benchmark, stratified 5-fold cross-validation. Set `SEED` to 42, 43 and 44 |
| `deit_block_pruning.py` | DeiT-S block-pruning study, 8 configurations x 3 seeds x 5 folds |
| `macs_energy_table.py` | Parameters, MACs and the MAC-based energy estimate |
| `reviewer_runs.ipynb` | Manifest, splits, CPU latency, CNN baselines, group-preserving split, corrected statistics |
| `cnn_baselines.ipynb` | CNN baselines with matched classifier start and a learning rate chosen on validation images |
| `image_manifest.csv` | Every original image: class, MD5, pHash, duplicate group and type, retained or removed |
| `split_indices.csv` | Train, validation and test files for every seed and fold |
| `versions.json` | Software and hardware of the added runs |
| `results/` | Fold scores and latency tables behind the paper. `cnn_folds_untuned.csv` is the first CNN run with unmatched classifier start; the paper uses `cnn_folds.csv` |

The manifest, splits and versions files are written by `reviewer_runs.ipynb` (part A).

**Fold scores of the first runs:** `results/pruning_run1_folds.csv` is the first pruning run (Table VI). `results/pruning_run2_folds.csv` is the second run with the same seeds and splits. `results/benchmark_folds.csv` holds one of the two repeats behind Tables III and V (12 epochs; cleaned set with seeds 42, 43 and 44, and original set with seed 42).

**Data:** BananaLSD, Arman et al., Data in Brief 50, 109608 (2023), https://doi.org/10.17632/9tb7k297ff.1. The images are not copied here.

**Note on Pillow:** new Pillow versions refuse `ImageOps.posterize` with 0 bits, which RandAugment can ask for. `reviewer_runs.ipynb` contains a small fix that keeps the old behaviour. Add it to the two training scripts if they stop with "bits must be between or equal to 1 and 8".
