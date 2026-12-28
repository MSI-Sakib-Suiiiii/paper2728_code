#!/usr/bin/env python3
"""
DeiT-S block-pruning ablation on the cleaned BananaLSD dataset.

Follows the structured pruning ablation of Kabir et al., "From Lightweight CNNs to
SpikeNets" (arXiv:2602.09717), Table 3: whole modules are removed according to a
schedule (head-heavy, tail-heavy, alternating, refined), the pruned network is
trained, and accuracy, parameters and energy are reported for each schedule.

Here one "module" = one DeiT transformer block (B1 ... B12). Every block is residual
and keeps the same width (384), so any subset of blocks can be removed and the
network still runs.

Differences from that paper:
  * DeiT is a normal (non-spiking) network, so energy uses only MACs:
        E = N_MAC x 4.6 pJ          (the paper's CNN rule, from Horowitz 2014)
  * Kept blocks start from ImageNet weights and are fine-tuned. The paper trained
    from scratch.
  * Same protocol as our benchmark: 5-fold stratified CV, 12 epochs, class weights.

Output: one Excel file. Sheet "PruningTable" has the same layout as the paper's
Table 3 (a check mark per kept block, then Acc, F1, Params, MACs, Energy, latency).

Requirements:  pip install timm scikit-learn pandas openpyxl
"""

import glob
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageFile
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset

import timm
from timm.data import create_transform, resolve_model_data_config

ImageFile.LOAD_TRUNCATED_IMAGES = True


# =========================================================================== #
#  CONFIG -- edit this block
# =========================================================================== #

# Cleaned dataset: the folder that directly holds cordana/ healthy/ ...
# The line below finds it on Kaggle by its name. Or set a path by hand.
_hits = glob.glob("/kaggle/input/**/OriginalSet_dedup", recursive=True)
DATA_DIR = _hits[0] if _hits else None

OUTPUT_FILE = ("/kaggle/working/deit_block_pruning.xlsx"
               if Path("/kaggle/working").is_dir() else "deit_block_pruning.xlsx")

BASE_MODEL = "deit_small_patch16_224"     # 12 blocks, width 384

# Pruning schedules: (group, name, blocks KEPT). Block numbers start at 1.
# B1 is the first block after the patch embedding, B12 the last before the head.
# Each group has a mild (8 of 12 kept) and a strong (6 of 12 kept) version,
# except Alternating, which keeps every other block.
SCHEDULES = [
    ("Baseline",            "Full model", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
    ("Head-Heavy Pruning",  "Head-1",     [1, 2, 3, 4, 5, 6, 7, 8]),
    ("Head-Heavy Pruning",  "Head-2",     [1, 2, 3, 4, 5, 6]),
    ("Tail-Heavy Pruning",  "Tail-1",     [1, 6, 7, 8, 9, 10, 11, 12]),
    ("Tail-Heavy Pruning",  "Tail-2",     [1, 8, 9, 10, 11, 12]),
    ("Alternating Pruning", "Alt-1",      [1, 3, 5, 7, 9, 11]),
    ("Alternating Pruning", "Alt-2",      [2, 4, 6, 8, 10, 12]),
    # Refined Alternating (not run in this study): start from the best Alternating
    # set, keep its strongest blocks and swap one block. Examples:
    # ("Refined Alternating", "Ref-1", [2, 4, 6, 8, 10, 11]),
    # ("Refined Alternating", "Ref-2", [1, 4, 6, 8, 10, 12]),
]

# Unpruned small model for comparison: does pruning DeiT-S beat a model that is
# small from the start?
REFERENCE_MODELS = [
    ("Reference", "DeiT-Tiny (unpruned)", "deit_tiny_patch16_224"),
]

SEEDS = [42, 43, 44]       # 3 seeds -> 15 runs per schedule. Use [42] for a quick run.
KFOLD = 5
VAL_FRAC = 0.15
EPOCHS = 12
BATCH_SIZE = 16
LR = 1e-4
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
CLASS_WEIGHTS = True
NUM_WORKERS = 2

ENERGY_PJ_PER_MAC = 4.6    # Horowitz (2014), as in the paper
LATENCY_GPU = True         # batch-1 latency on the GPU
LATENCY_CPU = True         # batch-1 latency on the CPU (closer to a phone)

SELF_CHECK_ONLY = False    # True = run the quick check below and stop

# =========================================================================== #

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
N_BLOCKS = 12


# --------------------------------------------------------------------------- #
# Pruning, MACs, energy, latency
# --------------------------------------------------------------------------- #
def prune_blocks(model, keep):
    """Keep only the listed transformer blocks (1-based), in their original order."""
    keep = sorted(set(keep))
    if not keep or min(keep) < 1 or max(keep) > len(model.blocks):
        raise ValueError(f"Bad block list {keep} for a model with {len(model.blocks)} blocks")
    model.blocks = nn.Sequential(*[model.blocks[i - 1] for i in keep])
    return model


def vit_macs(model):
    """
    Exact MAC count for one image through a timm ViT / DeiT.
    Counts the patch embedding, every linear layer, both attention matrix
    products (Q x K^T and attention x V) and the classifier. LayerNorm, softmax
    and GELU are ignored, as is usual (they are well under 1% of the total).
    """
    pe = model.patch_embed
    conv = pe.proj
    n_patches = pe.num_patches
    n_tokens = n_patches + getattr(model, "num_prefix_tokens", 1)
    width = model.embed_dim

    macs = n_patches * conv.in_channels * conv.kernel_size[0] * conv.kernel_size[1] * conv.out_channels
    for blk in model.blocks:
        qkv, proj = blk.attn.qkv, blk.attn.proj
        fc1, fc2 = blk.mlp.fc1, blk.mlp.fc2
        inner = qkv.out_features // 3
        macs += n_tokens * qkv.in_features * qkv.out_features      # Q, K, V projections
        macs += 2 * n_tokens * n_tokens * inner                    # Q x K^T and attn x V
        macs += n_tokens * proj.in_features * proj.out_features    # output projection
        macs += n_tokens * fc1.in_features * fc1.out_features      # MLP up
        macs += n_tokens * fc2.in_features * fc2.out_features      # MLP down
    head = getattr(model, "head", None)
    if isinstance(head, nn.Linear):
        macs += head.in_features * head.out_features
    return int(macs)


def energy_mj(macs):
    return macs * ENERGY_PJ_PER_MAC * 1e-9     # pJ -> mJ


@torch.no_grad()
def measure_latency(model, device, size, warmup, iters):
    """Batch-1 latency in ms per image, fp32, after a warm-up."""
    model = model.to(device).eval()
    x = torch.randn(1, 3, size, size, device=device)
    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0


def build_model(spec, n_classes):
    """spec = ('prune', keep_list) or ('model', timm_id). Returns a fresh model."""
    kind, value = spec
    if kind == "prune":
        model = timm.create_model(BASE_MODEL, pretrained=True, num_classes=n_classes)
        return prune_blocks(model, value)
    return timm.create_model(value, pretrained=True, num_classes=n_classes)


def self_check(n_classes=4):
    """Quick sanity check: pruning runs, output shape is right, MACs look right."""
    print("Self-check")
    full = timm.create_model(BASE_MODEL, pretrained=False, num_classes=n_classes).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert full(x).shape == (2, n_classes)
    m_full = vit_macs(full)
    print(f"  full DeiT-S : {len(full.blocks)} blocks, "
          f"{sum(p.numel() for p in full.parameters())/1e6:.2f} M params, {m_full/1e9:.3f} G MACs "
          f"(published figure for DeiT-S is about 4.6 G)")
    half = prune_blocks(timm.create_model(BASE_MODEL, pretrained=False,
                                          num_classes=n_classes), [1, 3, 5, 7, 9, 11]).eval()
    with torch.no_grad():
        assert half(x).shape == (2, n_classes)
    print(f"  Alt-1 (6 blocks): {sum(p.numel() for p in half.parameters())/1e6:.2f} M params, "
          f"{vit_macs(half)/1e9:.3f} G MACs")
    print("  OK: pruned models run and give the right output shape\n")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
class ImageListDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples, self.transform = samples, transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        return self.transform(Image.open(path).convert("RGB")), label


def load_samples(data_dir):
    data_dir = Path(data_dir)
    classes = sorted(d.name for d in data_dir.iterdir() if d.is_dir())
    samples = [(p, i) for i, c in enumerate(classes)
               for p in sorted((data_dir / c).iterdir()) if p.suffix.lower() in IMG_EXT]
    if not samples:
        raise RuntimeError(f"No images found under {data_dir}")
    return classes, samples


def build_folds(samples, seed):
    """Same splitting as the benchmark script: stratified k-fold + stratified val split."""
    labels = np.array([l for _, l in samples])
    idx = np.arange(len(samples))
    skf = StratifiedKFold(n_splits=KFOLD, shuffle=True, random_state=seed)
    folds = []
    for f, (trval, test) in enumerate(skf.split(idx, labels), start=1):
        val_size = float(np.clip(VAL_FRAC * len(idx) / len(trval), 0.05, 0.40))
        tr, va = train_test_split(trval, test_size=val_size, stratify=labels[trval],
                                  random_state=seed + f)
        pick = lambda ii: [samples[i] for i in ii]
        folds.append((f, pick(tr), pick(va), pick(test)))
    return folds


def make_loader(samples, tf, shuffle):
    return DataLoader(ImageListDataset(samples, tf), batch_size=BATCH_SIZE, shuffle=shuffle,
                      num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available(),
                      persistent_workers=NUM_WORKERS > 0)


# --------------------------------------------------------------------------- #
# Train / evaluate
# --------------------------------------------------------------------------- #
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    yt, yp = [], []
    for x, y in loader:
        with torch.autocast(device_type=device.type, enabled=amp):
            out = model(x.to(device, non_blocking=True))
        yp.append(out.argmax(1).cpu())
        yt.append(y)
    return torch.cat(yt).numpy(), torch.cat(yp).numpy()


def train(model, train_loader, val_loader, device, amp, class_weight):
    crit = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING, weight=class_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    best_f1, best_state = -1.0, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        sched.step()
        yt, yp = predict(model, val_loader, device, amp)
        f1 = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)[2]
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def fold_metrics(yt, yp, n_classes):
    cm = confusion_matrix(yt, yp, labels=range(n_classes))
    tp = np.diag(cm)
    p, r, f1, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
    return {"Accuracy": accuracy_score(yt, yp), "Precision": p, "Recall": r, "F1": f1,
            "TP": int(tp.sum()), "FP": int(cm.sum() - tp.sum()), "FN": int(cm.sum() - tp.sum())}


def per_class_rows(name, yt, yp, classes):
    cm = confusion_matrix(yt, yp, labels=range(len(classes)))
    tp = np.diag(cm)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    p, r, f1, sup = precision_recall_fscore_support(yt, yp, labels=range(len(classes)),
                                                    zero_division=0)
    return [{"Schedule": name, "Class": c, "Precision": round(p[i], 4), "Recall": round(r[i], 4),
             "F1": round(f1[i], 4), "TP": int(tp[i]), "FP": int(fp[i]), "FN": int(fn[i]),
             "Support": int(sup[i])} for i, c in enumerate(classes)]


# --------------------------------------------------------------------------- #
# Excel
# --------------------------------------------------------------------------- #
def write_excel(table, fold_rows, class_rows, confusions, classes, data_dir):
    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as w:
        pd.DataFrame(table).to_excel(w, sheet_name="PruningTable", index=False)
        pd.DataFrame(class_rows).to_excel(w, sheet_name="PerClass", index=False)
        pd.DataFrame(fold_rows).to_excel(w, sheet_name="FoldDetails", index=False)
        for name, cm in confusions.items():
            pd.DataFrame(cm, index=classes, columns=classes).to_excel(
                w, sheet_name=f"CM_{name}"[:31].replace("/", "-"))
        pd.DataFrame([
            ("Data dir", str(data_dir)), ("Base model", BASE_MODEL),
            ("Protocol", f"{KFOLD}-fold stratified CV"), ("Seeds", ", ".join(map(str, SEEDS))),
            ("Epochs", EPOCHS), ("Batch size", BATCH_SIZE), ("Learning rate", LR),
            ("Weight decay", WEIGHT_DECAY), ("Label smoothing", LABEL_SMOOTHING),
            ("Class weights", CLASS_WEIGHTS), ("Init", "ImageNet weights, kept blocks fine-tuned"),
            ("Energy model", f"E = MACs x {ENERGY_PJ_PER_MAC} pJ (Horowitz 2014)"),
            ("Latency", "batch 1, fp32, after warm-up"),
        ], columns=["Setting", "Value"]).to_excel(w, sheet_name="Config", index=False)
        for ws in w.book.worksheets:
            for col in ws.columns:
                width = max((len(str(c.value)) for c in col if c.value is not None), default=6)
                ws.column_dimensions[col[0].column_letter].width = min(width + 2, 40)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    self_check()
    if SELF_CHECK_ONLY:
        return
    if not DATA_DIR:
        raise FileNotFoundError("DATA_DIR not found. Set it in the CONFIG block to the "
                                "folder that holds cordana/, healthy/, pestalotiopsis/, sigatoka/.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    classes, samples = load_samples(DATA_DIR)
    n_cls = len(classes)
    print(f"Device {device} | data {DATA_DIR}")
    print(f"{len(samples)} images, classes: {classes}")

    configs = [(g, n, ("prune", keep)) for g, n, keep in SCHEDULES] + \
              [(g, n, ("model", mid)) for g, n, mid in REFERENCE_MODELS]
    print(f"{len(configs)} configurations x {len(SEEDS)} seeds x {KFOLD} folds "
          f"= {len(configs) * len(SEEDS) * KFOLD} training runs\n")

    folds_by_seed = {s: build_folds(samples, s) for s in SEEDS}
    table, fold_rows, class_rows, confusions = [], [], [], {}
    base_params = None

    for group, name, spec in configs:
        print(f"=== {group} / {name} ===")

        # Size, compute, energy and latency depend only on the architecture
        probe = build_model(spec, n_cls)
        params = sum(p.numel() for p in probe.parameters())
        macs = vit_macs(probe)
        size = resolve_model_data_config(probe)["input_size"][-1]
        lat_gpu = measure_latency(probe, device, size, 30, 200) if LATENCY_GPU and amp else None
        lat_cpu = measure_latency(probe, torch.device("cpu"), size, 5, 30) if LATENCY_CPU else None
        if base_params is None and spec[0] == "prune" and len(spec[1]) == N_BLOCKS:
            base_params = params
        del probe

        runs, all_t, all_p = [], [], []
        for seed in SEEDS:
            for fold, tr, va, te in folds_by_seed[seed]:
                set_seed(seed)
                model = build_model(spec, n_cls).to(device)
                cfg = resolve_model_data_config(model)
                train_tf = create_transform(**cfg, is_training=True,
                                            auto_augment="rand-m9-mstd0.5-inc1", re_prob=0.25)
                eval_tf = create_transform(**cfg, is_training=False)
                cw = None
                if CLASS_WEIGHTS:
                    c = np.bincount([l for _, l in tr], minlength=n_cls)
                    cw = torch.tensor(c.sum() / (n_cls * np.maximum(c, 1)),
                                      dtype=torch.float32, device=device)
                model = train(model, make_loader(tr, train_tf, True),
                              make_loader(va, eval_tf, False), device, amp, cw)
                yt, yp = predict(model, make_loader(te, eval_tf, False), device, amp)
                m = fold_metrics(yt, yp, n_cls)
                runs.append(m)
                all_t.append(yt)
                all_p.append(yp)
                fold_rows.append({"Schedule": name, "Seed": seed, "Fold": fold,
                                  **{k: (round(v, 4) if isinstance(v, float) else v)
                                     for k, v in m.items()}})
                print(f"  seed {seed} fold {fold}: acc {m['Accuracy']:.4f}  F1 {m['F1']:.4f}")
                del model
                torch.cuda.empty_cache()

        yt, yp = np.concatenate(all_t), np.concatenate(all_p)
        confusions[name] = confusion_matrix(yt, yp, labels=range(n_cls))
        class_rows += per_class_rows(name, yt, yp, classes)

        acc = np.array([r["Accuracy"] for r in runs])
        f1 = np.array([r["F1"] for r in runs])
        row = {"Group": group, "Schedule": name}
        if spec[0] == "prune":
            for b in range(1, N_BLOCKS + 1):
                row[f"B{b}"] = "✓" if b in spec[1] else "–"
            row["Blocks kept"] = len(spec[1])
        else:
            for b in range(1, N_BLOCKS + 1):
                row[f"B{b}"] = ""
            row["Blocks kept"] = f"{spec[1]}"
        row.update({
            "Acc": round(acc.mean(), 4), "Acc SD": round(acc.std(ddof=1), 4),
            "F1": round(f1.mean(), 4), "F1 SD": round(f1.std(ddof=1), 4),
            "Precision": round(np.mean([r["Precision"] for r in runs]), 4),
            "Recall": round(np.mean([r["Recall"] for r in runs]), 4),
            "Errors (all runs)": int(sum(r["FN"] for r in runs)),
            "Params": params,
            "Params (M)": round(params / 1e6, 2),
            "Params vs full": (f"{params / base_params:.0%}" if base_params else ""),
            "MACs (G)": round(macs / 1e9, 3),
            "E (mJ)": round(energy_mj(macs), 3),
            "Latency GPU (ms)": round(lat_gpu, 2) if lat_gpu is not None else "",
            "Latency CPU (ms)": round(lat_cpu, 1) if lat_cpu is not None else "",
        })
        table.append(row)
        print(f"  -> F1 {row['F1']:.4f} +/- {row['F1 SD']:.4f} | {row['Params (M)']} M params | "
              f"{row['MACs (G)']} G MACs | {row['E (mJ)']} mJ\n")

        # Crash-safe: rewrite the workbook after every configuration
        write_excel(table, fold_rows, class_rows, confusions, classes, DATA_DIR)

    show = ["Schedule"] + [f"B{b}" for b in range(1, N_BLOCKS + 1)] + \
           ["Acc", "F1", "F1 SD", "Params (M)", "E (mJ)", "Latency CPU (ms)"]
    print(pd.DataFrame(table)[show].to_string(index=False))
    print(f"\nSaved -> {Path(OUTPUT_FILE).resolve()}")


if __name__ == "__main__":
    main()
