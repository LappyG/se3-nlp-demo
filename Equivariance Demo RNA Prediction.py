"""
SE(3) Equivariance Demo
=======================
Maps SE(3) equivariance concepts to NLP analogies.

Usage:
    python demo/equivariance_demo.py
    python demo/equivariance_demo.py --angle 45
    python demo/equivariance_demo.py --axis y --angle 120
"""

import argparse
import math
import torch
import torch.nn as nn

torch.manual_seed(42)

# ── Rotation ──────────────────────────────────────────────────────────────────

def rotation_matrix(axis: str = "z", degrees: float = 90.0) -> torch.Tensor:
    t = math.radians(degrees)
    c, s = math.cos(t), math.sin(t)
    if axis == "z":
        return torch.tensor([[c,-s,0],[s,c,0],[0,0,1]], dtype=torch.float32)
    elif axis == "y":
        return torch.tensor([[c,0,s],[0,1,0],[-s,0,c]], dtype=torch.float32)
    else:
        return torch.tensor([[1,0,0],[0,c,-s],[0,s,c]], dtype=torch.float32)

def rotate(coords: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    return coords @ R.T

# ── Invariant features ────────────────────────────────────────────────────────

def pairwise_distances(coords: torch.Tensor) -> torch.Tensor:
    """
    NLP parallel: relative position bias — scalar relationship
    between every pair of tokens. Invariant under rotation.
    coords: (N, 3) → (N, N)
    """
    diff = coords.unsqueeze(0) - coords.unsqueeze(1)
    return diff.norm(dim=-1)

# ── Model 1: Naive MLP (not equivariant) ─────────────────────────────────────

class NaiveMLP(nn.Module):
    """
    NLP parallel: transformer using absolute token positions.
    Uses raw (x,y,z) — breaks rotation symmetry.
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
            nn.Linear(32, 3)
        )

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.net(coords)

# ── Model 2: SE(3)-equivariant attention ──────────────────────────────────────

class SE3AttentionLayer(nn.Module):
    """
    NLP parallel: self-attention with relative position bias.

    Attention weights built from distances (invariant scalars)
    → scores don't change under rotation.

    Output = weighted sum of displacement vectors (equivariant)
    → rotates consistently with the input molecule.

    f(R·x) = R·f(x)  ← equivariance condition
    """
    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        D = pairwise_distances(coords)                          # (N,N) invariant
        attn = torch.softmax(-D, dim=-1)                       # (N,N) invariant
        displacements = coords.unsqueeze(0) - coords.unsqueeze(1)  # (N,N,3) equivariant
        updates = (attn.unsqueeze(-1) * displacements).sum(1)  # (N,3) equivariant
        return coords + updates

class SE3Model(nn.Module):
    def __init__(self, depth: int = 2):
        super().__init__()
        self.layers = nn.ModuleList([SE3AttentionLayer() for _ in range(depth)])

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            coords = layer(coords)
        return coords

# ── Equivariance test ─────────────────────────────────────────────────────────

def equivariance_error(model, coords, R):
    """
    Tests: does f(R·x) ≈ R·f(x)?
    If yes → model is equivariant. Error should be ~0.
    """
    out_orig    = model(coords)
    out_rotated = model(rotate(coords, R))
    expected    = rotate(out_orig, R)
    return (out_rotated - expected).norm().item()

# ── Main demo ─────────────────────────────────────────────────────────────────

def run(axis: str = "z", degrees: float = 90.0):
    tokens = ["A", "U", "G", "C", "A"]
    coords = torch.tensor([
        [ 1.0,  0.0,  0.0],
        [ 0.0,  1.5,  0.5],
        [-1.0,  0.5, -0.5],
        [ 0.5, -1.0,  1.0],
        [-0.5, -0.5, -1.0],
    ])

    R   = rotation_matrix(axis, degrees)
    mlp = NaiveMLP()
    se3 = SE3Model(depth=2)

    mlp_err  = equivariance_error(mlp, coords, R)
    se3_err  = equivariance_error(se3, coords, R)

    D_orig = pairwise_distances(coords)
    D_rot  = pairwise_distances(rotate(coords, R))
    inv_err = (D_orig - D_rot).abs().max().item()

    W = 62
    print(f"\n{'─'*W}")
    print(f"  SE(3) Equivariance Demo  |  axis={axis}  angle={degrees}°")
    print(f"  Tokens: {tokens}")
    print(f"{'─'*W}\n")

    print(f"  [1] Naive MLP        error: {mlp_err:.4f}   {'BROKEN ✗' if mlp_err > 0.1 else 'OK ✓'}")
    print(f"      NLP parallel: transformer using absolute token positions\n")

    print(f"  [2] SE(3) attention  error: {se3_err:.2e}   {'OK ✓' if se3_err < 1e-4 else 'BROKEN ✗'}")
    print(f"      NLP parallel: attention with relative position bias\n")

    print(f"  [3] Distance matrix  drift: {inv_err:.2e}   {'INVARIANT ✓' if inv_err < 1e-5 else 'CHANGED ✗'}")
    print(f"      NLP parallel: attention logits are permutation-invariant scalars\n")

    print(f"{'─'*W}")
    print(f"  Equivariance condition:  f(R·x) = R·f(x)")
    print(f"  Invariance condition:    f(R·x) = f(x)")
    print(f"{'─'*W}\n")

    return {"mlp_error": mlp_err, "se3_error": se3_err, "inv_drift": inv_err}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--axis",   default="z", choices=["x","y","z"])
    parser.add_argument("--angle",  default=90.0, type=float)
    args = parser.parse_args()
    run(axis=args.axis, degrees=args.angle)
