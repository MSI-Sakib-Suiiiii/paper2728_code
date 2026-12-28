#!/usr/bin/env python3
"""
BananaLSD benchmark: MobileViT vs TinyViT vs Swin Transformer vs DeiT vs EfficientFormer

Point DATA_DIR straight at the folder holding the class subfolders:

    OriginalSet/
      cordana/  healthy/  pestalotiopsis/  sigatoka/

Class names are read from the subfolder names, so any number of classes works.
Augmentation is applied on the fly by timm (RandAugment + random erasing, fresh
every epoch), so no pre-generated augmented copies are needed.

Evaluation protocol (--kfold):
  0 (default)  Single stratified holdout split, 70/15/15. Fast.
  5 (or any k) Stratified k-fold cross-validation. Every image is tested exactly
               once, metrics are reported as mean +/- std across folds, and the
               confusion matrix is pooled from out-of-fold predictions. Costs k
               times the compute but is the right protocol for a dataset this
               small, where a single split's test set is only ~15% of the images.

Setup:
    Open the CONFIG block below the imports and set DATA_DIR to your BananaLSD
    folder. Everything else (models, folds, epochs, batch size) lives there too.

Usage:
    python bananalsd_benchmark.py                       # uses the CONFIG block
    python bananalsd_benchmark.py --kfold 0             # quick single-split run
    python bananalsd_benchmark.py --models MobileViT DeiT
    python bananalsd_benchmark.py --data-dir "D:/data/BananaLSD"   # one-off path

Requirements:
    pip install torch torchvision timm scikit-learn pandas openpyxl numpy pillow
"""

import argparse
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset

import timm
from timm.data import create_transform, resolve_model_data_config


# =========================================================================== #
#  CONFIG -- edit this block. Every value can still be overridden on the CLI.
# =========================================================================== #

# Path to the folder that DIRECTLY contains the class subfolders
# (cordana/, healthy/, pestalotiopsis/, sigatoka/).
#
# Leave DATA_DIR as None to search automatically under SEARCH_ROOTS. This is the
# easy option on Kaggle and Colab, where the mounted path is long and easy to
# mistype. Set it to a real path to skip the search.
#   Windows : r"C:\Users\you\Desktop\BananaLSD\OriginalSet"  (raw string, note the r)
#   Linux   : "/home/you/datasets/BananaLSD/OriginalSet"
#   Kaggle  : "/kaggle/input/<slug>/.../BananaLSD/OriginalSet"
#   Colab   : "/content/drive/MyDrive/BananaLSD/OriginalSet"
DATA_DIR = None

# Only used when DATA_DIR is None. The first folder found underneath these that
# directly contains image files in its subfolders wins.
SEARCH_ROOTS = ["/kaggle/input", "/content", "."]

# Folder names to skip during that search, so the augmented copies are never
# picked up by accident.
SKIP_DIRS = ["AugmentedSet"]

# Where the results workbook is written.
# On Kaggle this MUST be under /kaggle/working -- the input folder is read-only.
OUTPUT_FILE = "/kaggle/working/bananalsd_benchmark.xlsx" \
    if Path("/kaggle/working").is_dir() else "bananalsd_benchmark.xlsx"

# Which models to benchmark. Comment out any line to skip that model.
MODELS = [
    "MobileViT",
    "TinyViT",
    "SwinTransformer",
    "DeiT",
    "EfficientFormer",
]

# Training defaults, tuned for roughly 900 images
KFOLD = 5               # 0 = single holdout split, 5 = 5-fold stratified CV
TEST_FRAC = 0.15        # holdout mode only
VAL_FRAC = 0.15
EPOCHS = 12
BATCH_SIZE = 16
LR = 1e-4
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
CLASS_WEIGHTS = True    # True if one class is much smaller than the others
NUM_WORKERS = 2         # Kaggle/Colab give ~2 cores; raise to 4-8 on a local PC
SEED = 42

# =========================================================================== #


def in_notebook():
    """True when running inside a Jupyter / Colab kernel rather than a terminal."""
    try:
        from IPython import get_ipython
        shell = get_ipython()
        return shell is not None and "IPKernelApp" in shell.config
    except Exception:
        return False


def holds_class_folders(path: Path):
    """True if path has subfolders and at least two of them contain images."""
    try:
        subs = [d for d in path.iterdir() if d.is_dir() and d.name not in SKIP_DIRS]
    except (PermissionError, OSError):
        return False
    with_images = 0
    for d in subs:
        try:
            if any(p.suffix.lower() in IMG_EXT for p in d.iterdir()):
                with_images += 1
        except (PermissionError, OSError):
            continue
    return with_images >= 2


def find_data_dir():
    """
    Walk SEARCH_ROOTS and return the first folder whose subfolders hold images.
    Used when DATA_DIR is left as None.
    """
    for root in SEARCH_ROOTS:
        root = Path(root).expanduser()
        if not root.is_dir():
            continue
        if holds_class_folders(root):
            return root.resolve()
        for dirpath, dirnames, _ in os.walk(root):
            dirnames[:] = [d for d in dirnames
                           if d not in SKIP_DIRS and not d.startswith(".")]
            for d in dirnames:
                cand = Path(dirpath) / d
                if holds_class_folders(cand):
                    return cand.resolve()
    raise FileNotFoundError(
        "Could not find the dataset automatically.\n"
        f"Searched under: {', '.join(SEARCH_ROOTS)}\n"
        "Fix: set DATA_DIR in the CONFIG block to the folder that directly "
        "contains cordana/, healthy/, pestalotiopsis/, sigatoka/."
    )


def resolve_data_dir(cli_value=None):
    """
    Return the dataset folder. Priority: --data-dir, then DATA_DIR, then an
    automatic search. The folder must contain the class subfolders directly.
    """
    chosen = cli_value or DATA_DIR
    if not chosen:
        found = find_data_dir()
        print(f"[auto] Found dataset at: {found}")
        return found

    path = Path(chosen).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {path}\n"
            f"Fix: edit DATA_DIR near the top of this file (or set it to None "
            f"to search automatically), or run with --data-dir \"path\"."
        )
    subdirs = [d for d in path.iterdir() if d.is_dir()]
    if not subdirs:
        raise FileNotFoundError(
            f"No class subfolders inside {path}\n"
            f"DATA_DIR must point at the folder that directly contains one "
            f"subfolder per class."
        )
    return path


# Key = name used in the report, value = timm model id.
# Swap in larger/smaller variants here if needed.
MODEL_ZOO = {
    "MobileViT":       "mobilevit_s",
    "TinyViT":         "tiny_vit_21m_224.dist_in22k_ft_in1k",
    "SwinTransformer": "swin_tiny_patch4_window7_224",
    "DeiT":            "deit_small_patch16_224",
    "EfficientFormer": "efficientformer_l1",
}

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

METRIC_KEYS = [
    "Accuracy",
    "Precision (macro)", "Recall (macro)", "F1 (macro)",
    "Precision (weighted)", "Recall (weighted)", "F1 (weighted)",
]

# Confusion-matrix counts. In multiclass these are summed over all classes, so
# TP = total correct and FP = FN = total wrong. The per-class breakdown in the
# PerClass_* sheets is the informative version.
COUNT_KEYS = ["TP", "FP", "FN", "TN"]


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class ImageListDataset(Dataset):
    """Dataset built from a (path, label) list so each split owns its transform."""

    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def detect_classes(data_dir: Path):
    """Class names come from the subfolder names, nothing is hardcoded."""
    return sorted(d.name for d in data_dir.iterdir() if d.is_dir())


def scan_dataset(data_dir: Path, classes):
    """Return a flat [(path, label), ...] list."""
    samples = []
    for label, c in enumerate(classes):
        folder = data_dir / c
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in IMG_EXT:
                samples.append((p, label))
    if not samples:
        # Most common cause: DATA_DIR is one level too high, so the "classes"
        # found are really wrapper folders. Point at the deeper one that holds
        # the images.
        hints = []
        for c in classes:
            inner = [d.name for d in sorted((data_dir / c).iterdir()) if d.is_dir()]
            if inner:
                hints.append(f"  {data_dir / c}\n      contains folders: "
                             f"{', '.join(inner[:8])}")
        extra = ""
        if hints:
            extra = ("\nThese subfolders hold more folders, not images. "
                     "DATA_DIR is probably one level too high:\n"
                     + "\n".join(hints)
                     + "\nSet DATA_DIR to whichever of those holds the class folders.")
        raise RuntimeError(
            f"No images found under {data_dir}\n"
            f"Subfolders seen: {', '.join(classes) or '(none)'}{extra}"
        )
    return samples


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def build_folds(samples, args):
    """
    Yield (fold_id, train_samples, val_samples, test_samples).
    Every split is stratified by class.
    """
    labels = np.array([lbl for _, lbl in samples])
    idx = np.arange(len(samples))

    if args.kfold and args.kfold > 1:
        skf = StratifiedKFold(n_splits=args.kfold, shuffle=True, random_state=args.seed)
        splits = list(skf.split(idx, labels))
    else:
        tr, te = train_test_split(
            idx, test_size=args.test_frac, stratify=labels, random_state=args.seed
        )
        splits = [(tr, te)]

    folds = []
    for f, (trval_idx, test_idx) in enumerate(splits, start=1):
        # Carve validation out of the remaining data, keeping it ~val_frac of the
        # full dataset regardless of how large the test fold is.
        val_size = args.val_frac * len(idx) / len(trval_idx)
        val_size = float(np.clip(val_size, 0.05, 0.40))
        tr_idx, val_idx = train_test_split(
            trval_idx,
            test_size=val_size,
            stratify=labels[trval_idx],
            random_state=args.seed + f,
        )
        pick = lambda ii: [samples[i] for i in ii]
        folds.append((f, pick(tr_idx), pick(val_idx), pick(test_idx)))
    return folds


def split_frame(folds, classes):
    """Per-class counts for each fold, for the record."""
    rows = []
    for f, tr, va, te in folds:
        for name, part in (("Train", tr), ("Val", va), ("Test", te)):
            counts = np.bincount([lbl for _, lbl in part], minlength=len(classes))
            row = {"Fold": f, "Split": name, "Total": int(counts.sum())}
            row.update({c: int(counts[i]) for i, c in enumerate(classes)})
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Training and evaluation
# --------------------------------------------------------------------------- #
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def make_loader(samples, tf, batch_size, workers, shuffle):
    return DataLoader(
        ImageListDataset(samples, tf),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )


@torch.no_grad()
def evaluate(model, loader, device, amp):
    """Return (y_true, y_pred, latency_ms_per_image)."""
    model.eval()
    y_true, y_pred = [], []
    n_images, total_time = 0, 0.0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(images)
        if device.type == "cuda":
            torch.cuda.synchronize()
        total_time += time.perf_counter() - t0
        n_images += images.size(0)
        y_pred.append(logits.argmax(1).cpu())
        y_true.append(targets)
    return (
        torch.cat(y_true).numpy(),
        torch.cat(y_pred).numpy(),
        total_time / max(n_images, 1) * 1000.0,
    )


def train_one_model(model, train_loader, val_loader, device, args, class_weight, fold):
    """Fine-tune and keep the checkpoint with the best macro-F1 on validation."""
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing,
                                    weight=class_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp)

    best_f1, best_state, history = -1.0, None, []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running, seen = 0.0, 0
        t0 = time.perf_counter()
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=args.amp):
                loss = criterion(model(images), targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * images.size(0)
            seen += images.size(0)
        scheduler.step()

        y_true, y_pred, _ = evaluate(model, val_loader, device, args.amp)
        val_acc = accuracy_score(y_true, y_pred)
        _, _, val_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0)
        dt = time.perf_counter() - t0

        history.append({
            "Fold": fold,
            "Epoch": epoch,
            "Train Loss": round(running / max(seen, 1), 4),
            "Val Accuracy": round(val_acc, 4),
            "Val F1 (macro)": round(val_f1, 4),
            "LR": optimizer.param_groups[0]["lr"],
            "Epoch Time (s)": round(dt, 1),
        })
        print(f"    epoch {epoch:>2}/{args.epochs} | loss {running/max(seen,1):.4f} | "
              f"val acc {val_acc:.4f} | val F1 {val_f1:.4f} | {dt:.0f}s")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


# --------------------------------------------------------------------------- #
# Metrics and reporting
# --------------------------------------------------------------------------- #
def confusion_counts(y_true, y_pred, n_classes):
    """
    Per-class TP / FP / FN / TN derived from the confusion matrix, one-vs-rest.
    Returns (cm, tp, fp, fn, tn) as numpy arrays of length n_classes.
    """
    cm = confusion_matrix(y_true, y_pred, labels=range(n_classes))
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp      # predicted as this class but actually another
    fn = cm.sum(axis=1) - tp      # actually this class but predicted as another
    tn = cm.sum() - (tp + fp + fn)
    return cm, tp, fp, fn, tn


def compute_metrics(y_true, y_pred, n_classes):
    p_ma, r_ma, f1_ma, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0)
    _, tp, fp, fn, tn = confusion_counts(y_true, y_pred, n_classes)
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision (macro)": p_ma,
        "Recall (macro)": r_ma,
        "F1 (macro)": f1_ma,
        "Precision (weighted)": p_wt,
        "Recall (weighted)": r_wt,
        "F1 (weighted)": f1_wt,
        "TP": int(tp.sum()),
        "FP": int(fp.sum()),
        "FN": int(fn.sum()),
        "TN": int(tn.sum()),
    }


def summarise(name, timm_id, fold_metrics, counts, n_params, latency,
              train_time, n_folds):
    """
    Mean across folds (with SD when k > 1) for the rate metrics, plus the
    pooled confusion counts, which are totalled rather than averaged.
    """
    row = {"Model": name, "timm ID": timm_id, "Folds": n_folds}
    for k in METRIC_KEYS:
        vals = np.array([m[k] for m in fold_metrics])
        row[k] = round(float(vals.mean()), 4)
        if n_folds > 1:
            row[f"{k} SD"] = round(float(vals.std(ddof=1)), 4)
    for k in COUNT_KEYS:
        row[k] = int(counts[k])
    row["Params (M)"] = round(n_params / 1e6, 2)
    row["Latency (ms/img)"] = round(latency, 2)
    row["Train Time (s)"] = round(train_time, 1)
    return row


def per_class_frame(y_true, y_pred, classes):
    """Per-class rates plus the raw TP / FP / FN / TN behind them."""
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(classes)), zero_division=0)
    _, tp, fp, fn, tn = confusion_counts(y_true, y_pred, len(classes))
    df = pd.DataFrame({
        "Class": classes,
        "Accuracy": np.round((tp + tn) / max(len(y_true), 1), 4),
        "Precision": np.round(p, 4),
        "Recall": np.round(r, 4),
        "F1": np.round(f1, 4),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Support": sup,
    })
    # Totals row so the sheet reconciles with Summary
    df.loc[len(df)] = {
        "Class": "TOTAL",
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(float(p.mean()), 4),
        "Recall": round(float(r.mean()), 4),
        "F1": round(float(f1.mean()), 4),
        "TP": int(tp.sum()), "FP": int(fp.sum()),
        "FN": int(fn.sum()), "TN": int(tn.sum()),
        "Support": int(sup.sum()),
    }
    return df


def write_excel(path, summary, fold_rows, per_class, confusions, histories,
                splits_df, classes, args):
    """Write everything into one workbook."""
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        pd.DataFrame(summary).sort_values("F1 (macro)", ascending=False).to_excel(
            writer, sheet_name="Summary", index=False)

        # All models' per-class rows stacked into one table for easy comparison
        combined = pd.concat(
            [df.assign(Model=name) for name, df in per_class.items()],
            ignore_index=True,
        ) if per_class else pd.DataFrame()
        if not combined.empty:
            cols = ["Model"] + [c for c in combined.columns if c != "Model"]
            combined[cols].to_excel(writer, sheet_name="PerClass_All", index=False)

        if fold_rows:
            pd.DataFrame(fold_rows).to_excel(writer, sheet_name="FoldDetails", index=False)
        splits_df.to_excel(writer, sheet_name="SplitCounts", index=False)

        for name, df in per_class.items():
            df.to_excel(writer, sheet_name=f"PerClass_{name}"[:31], index=False)
        for name, cm in confusions.items():
            pd.DataFrame(cm, index=classes, columns=classes).to_excel(
                writer, sheet_name=f"CM_{name}"[:31])
        for name, hist in histories.items():
            if hist:
                pd.DataFrame(hist).to_excel(writer, sheet_name=f"Hist_{name}"[:31], index=False)

        pd.DataFrame([
            {"Setting": "Data dir", "Value": str(args.data_dir)},
            {"Setting": "Protocol", "Value": (f"{args.kfold}-fold stratified CV"
                                              if args.kfold > 1 else "single holdout split")},
            {"Setting": "Classes", "Value": ", ".join(classes)},
            {"Setting": "Test/Val fraction", "Value": f"{args.test_frac}/{args.val_frac}"},
            {"Setting": "Epochs", "Value": args.epochs},
            {"Setting": "Batch size", "Value": args.batch_size},
            {"Setting": "Learning rate", "Value": args.lr},
            {"Setting": "Weight decay", "Value": args.weight_decay},
            {"Setting": "Label smoothing", "Value": args.label_smoothing},
            {"Setting": "Class weights", "Value": args.class_weights},
            {"Setting": "Pretrained", "Value": not args.no_pretrained},
            {"Setting": "Mixed precision", "Value": args.amp},
            {"Setting": "Seed", "Value": args.seed},
        ]).to_excel(writer, sheet_name="Config", index=False)

        # Auto-fit column widths
        for ws in writer.book.worksheets:
            for col in ws.columns:
                w = max((len(str(c.value)) for c in col if c.value is not None), default=8)
                ws.column_dimensions[col[0].column_letter].width = min(w + 3, 45)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="BananaLSD 5-model ViT benchmark -> Excel")
    ap.add_argument("--data-dir", default=None,
                    help="Overrides DATA_DIR in the CONFIG block at the top of this file")
    ap.add_argument("--output", type=Path, default=Path(OUTPUT_FILE))
    ap.add_argument("--models", nargs="*", default=MODELS,
                    choices=list(MODEL_ZOO.keys()))
    ap.add_argument("--kfold", type=int, default=KFOLD,
                    help="0 = single holdout split; 5 = 5-fold stratified CV")
    ap.add_argument("--test-frac", type=float, default=TEST_FRAC,
                    help="Holdout mode only; ignored when --kfold > 1")
    ap.add_argument("--val-frac", type=float, default=VAL_FRAC)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    ap.add_argument("--label-smoothing", type=float, default=LABEL_SMOOTHING)
    ap.add_argument("--class-weights", action="store_true", default=CLASS_WEIGHTS,
                    help="Inverse-frequency loss weights for imbalanced classes")
    ap.add_argument("--workers", type=int, default=NUM_WORKERS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.set_defaults(amp=True)

    # In Jupyter / Colab the kernel injects its own "-f <kernel.json>" argument,
    # which argparse would reject. Inside a notebook, ignore sys.argv entirely
    # and use the CONFIG block defaults.
    args = ap.parse_args([] if in_notebook() else None)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.amp = args.amp and device.type == "cuda"
    print(f"Device: {device} | AMP: {args.amp}")

    args.data_dir = resolve_data_dir(args.data_dir)
    print(f"Dataset: {args.data_dir}")

    classes = detect_classes(args.data_dir)
    samples = scan_dataset(args.data_dir, classes)

    counts = np.bincount([lbl for _, lbl in samples], minlength=len(classes))
    print(f"Classes ({len(classes)}): " +
          ", ".join(f"{c}={counts[i]}" for i, c in enumerate(classes)))
    print(f"Total: {len(samples)} images")

    folds = build_folds(samples, args)
    n_folds = len(folds)
    protocol = f"{args.kfold}-fold CV" if args.kfold > 1 else "single holdout split"
    print(f"Protocol: {protocol}  ->  {len(args.models)} models x {n_folds} "
          f"run(s) = {len(args.models) * n_folds} training runs\n")
    if n_folds == 1:
        print("[note] Test set is small, so differences of ~1% between models may be "
              "split noise. Use --kfold 5 for mean +/- std across folds.\n")

    splits_df = split_frame(folds, classes)
    print(splits_df.to_string(index=False) + "\n")

    summary, fold_rows, per_class, confusions, histories = [], [], {}, {}, {}

    for name in args.models:
        timm_id = MODEL_ZOO[name]
        print(f"=== {name}  ({timm_id}) ===")

        fold_metrics, oof_true, oof_pred, hist_all = [], [], [], []
        latencies, n_params, total_train_time = [], 0, 0.0
        failed = False

        for fold, train_s, val_s, test_s in folds:
            print(f"  -- fold {fold}/{n_folds} "
                  f"(train {len(train_s)} / val {len(val_s)} / test {len(test_s)})")
            try:
                model = timm.create_model(timm_id, pretrained=not args.no_pretrained,
                                          num_classes=len(classes)).to(device)
            except Exception as e:
                print(f"  [skip] model failed to load: {e}\n")
                failed = True
                break

            # Each backbone gets its own correct resize / mean / std
            cfg = resolve_model_data_config(model)
            train_tf = create_transform(**cfg, is_training=True,
                                        auto_augment="rand-m9-mstd0.5-inc1", re_prob=0.25)
            eval_tf = create_transform(**cfg, is_training=False)

            class_weight = None
            if args.class_weights:
                c = np.bincount([lbl for _, lbl in train_s], minlength=len(classes))
                w = c.sum() / (len(classes) * np.maximum(c, 1))
                class_weight = torch.tensor(w, dtype=torch.float32, device=device)

            train_loader = make_loader(train_s, train_tf, args.batch_size, args.workers, True)
            val_loader = make_loader(val_s, eval_tf, args.batch_size, args.workers, False)
            test_loader = make_loader(test_s, eval_tf, args.batch_size, args.workers, False)

            t0 = time.perf_counter()
            model, hist = train_one_model(model, train_loader, val_loader, device,
                                          args, class_weight, fold)
            total_train_time += time.perf_counter() - t0

            y_true, y_pred, latency = evaluate(model, test_loader, device, args.amp)
            m = compute_metrics(y_true, y_pred, len(classes))

            fold_metrics.append(m)
            oof_true.append(y_true)
            oof_pred.append(y_pred)
            latencies.append(latency)
            hist_all.extend(hist)
            n_params = sum(p.numel() for p in model.parameters())

            fold_rows.append({"Model": name, "Fold": fold,
                              **{k: round(m[k], 4) for k in METRIC_KEYS},
                              **{k: m[k] for k in COUNT_KEYS},
                              "Test N": len(test_s)})
            print(f"     test -> acc {m['Accuracy']:.4f} | P {m['Precision (macro)']:.4f} | "
                  f"R {m['Recall (macro)']:.4f} | F1 {m['F1 (macro)']:.4f}")

            del model
            torch.cuda.empty_cache()

        if failed or not fold_metrics:
            continue

        # Pooled out-of-fold predictions: in CV mode every image is covered once
        y_true = np.concatenate(oof_true)
        y_pred = np.concatenate(oof_pred)

        cm, tp, fp, fn, tn = confusion_counts(y_true, y_pred, len(classes))
        pooled_counts = {"TP": tp.sum(), "FP": fp.sum(),
                         "FN": fn.sum(), "TN": tn.sum()}

        summary.append(summarise(name, timm_id, fold_metrics, pooled_counts, n_params,
                                 float(np.mean(latencies)), total_train_time, n_folds))
        per_class[name] = per_class_frame(y_true, y_pred, classes)
        confusions[name] = cm
        histories[name] = hist_all

        f1s = [m["F1 (macro)"] for m in fold_metrics]
        spread = f" +/- {np.std(f1s, ddof=1):.4f}" if n_folds > 1 else ""
        print(f"  {name} overall F1 (macro): {np.mean(f1s):.4f}{spread}\n")

        # Crash-safe: rewrite the workbook after every model
        write_excel(args.output, summary, fold_rows, per_class, confusions,
                    histories, splits_df, classes, args)

    if not summary:
        print("No model completed successfully.")
        return

    print(pd.DataFrame(summary).sort_values("F1 (macro)", ascending=False).to_string(index=False))
    print(f"\nResults saved -> {args.output.resolve()}")


if __name__ == "__main__":
    main()
