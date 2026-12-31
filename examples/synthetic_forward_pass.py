"""Reproducible structural demonstration, not a trained model benchmark."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from polycryst import PolyCrystFormer, make_synthetic, seed_all
seed_all(42)
torch.set_num_threads(2)
x, y, _ = make_synthetic(4, 199)
model = PolyCrystFormer().eval()
with torch.no_grad():
    length, hazard = model(x)
assert length.shape == y.shape
assert torch.isfinite(length).all()
assert (hazard >= 0).all()
assert (length >= x[..., 7] - 1e-7).all()
assert (length <= x[..., 5] + 1e-7).all()
assert (torch.diff(length, dim=-1) >= -1e-7).all()
print(f"PASS: {tuple(length.shape)} synthetic predictions; nonnegative hazard, bounded monotonic growth.")
print("Untrained random initialization; this demonstrates structure, not predictive accuracy.")
