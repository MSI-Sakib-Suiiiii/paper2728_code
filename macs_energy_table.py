#!/usr/bin/env python3
"""
Params, MACs and estimated energy for the five benchmark models (Table III).

Counting method is the same as the pruning scripts:
  * MACs = PyTorch FLOP counter / 2, one image, each model's own input size
  * fused attention switched off so attention products are counted
  * E = MACs x 4.6 pJ (Horowitz 2014), shown in mJ

No dataset and no GPU needed. Runs in about a minute on CPU.
DeiT-S and Swin-T are included as a check: they should give 4.60 G and 4.49 G.

Requirements: pip install timm      (PyTorch >= 2.1)
"""

import torch
import timm
from timm.data import resolve_model_data_config
from torch.utils.flop_counter import FlopCounterMode

NUM_CLASSES = 4            # BananaLSD classes; changes params only slightly
ENERGY_PJ_PER_MAC = 4.6

MODELS = [
    ("DeiT-S",             "deit_small_patch16_224"),               # check: 4.60 G
    ("Swin-T",             "swin_tiny_patch4_window7_224"),         # check: 4.49 G
    ("EfficientFormer-L1", "efficientformer_l1"),
    ("TinyViT-21M",        "tiny_vit_21m_224.dist_in22k_ft_in1k"),
    ("MobileViT-S",        "mobilevit_s"),
]


@torch.no_grad()
def measure(timm_id):
    model = timm.create_model(timm_id, pretrained=False, num_classes=NUM_CLASSES).eval()
    for m in model.modules():                 # count attention as plain matmuls
        if hasattr(m, "fused_attn"):
            m.fused_attn = False
    size = resolve_model_data_config(model)["input_size"][-1]
    params = sum(p.numel() for p in model.parameters())
    with FlopCounterMode(display=False) as fc:
        model(torch.randn(1, 3, size, size))
    macs = fc.get_total_flops() / 2
    return size, params, macs


rows = []
for name, tid in MODELS:
    size, params, macs = measure(tid)
    energy = macs * ENERGY_PJ_PER_MAC * 1e-9          # pJ -> mJ
    rows.append((name, size, params / 1e6, macs / 1e9, energy))

print(f"{'Model':<20}{'Input':>7}{'Params (M)':>12}{'MACs (G)':>10}{'E (mJ)':>9}")
for name, size, p, g, e in rows:
    print(f"{name:<20}{size:>7}{p:>12.2f}{g:>10.2f}{e:>9.2f}")

print("\nCheck: DeiT-S should be 4.60 G and Swin-T 4.49 G (the values already in the paper).")

print("\nValues to paste into Table III of main.tex (MACs & E columns):")
for name, size, p, g, e in rows[2:]:
    print(f"  {name:<20} MACs = {g:.2f}   E = {e:.2f}")
