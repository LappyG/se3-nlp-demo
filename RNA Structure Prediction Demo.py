"""
SE(3) Equivariance Demo — NLP Class Project
============================================
Maps NLP concepts (permutation equivariance, attention invariance)
to SE(3) equivariance for RNA 3D structure prediction.

Shows:
  1. Standard MLP:  rotate input → output changes (broken)
  2. SE(3) model:   rotate input → output rotates identically (correct)
  3. Attention scores are invariant under rotation (key NLP parallel)

Requirements: pip install torch numpy
No GPU needed. Runs in ~5 seconds.
"""

import torch
import torch.nn as nn
import numpy as np

torch.manual_seed(42)

# ── helpers ──────────────────────────────────────────────────────────────────

def rotation_matrix(axis="z", degrees=90.0):
    """Returns a 3x3 rotation matrix around x/y/z axis."""
    theta = np.radians(degrees)
    c, s = np.cos(theta), np.sin(theta)
    if axis == "z":
        R = [[c, -s, 0], [s,  c, 0], [0,  0, 1]]
    elif axis == "y":
        R = [[ c, 0, s], [0,  1, 0], [-s, 0, c]]
    else:  # x
        R = [[1, 0,  0], [0,  c, -s], [0, s, c]]
    return torch.tensor(R, dtype=torch.float32)

def apply_rotation(coords, R):
    """coords: (N, 3)  R: (3, 3) → (N, 3)"""
    return coords @ R.T

def pairwise_distances(coords):
    """
    NLP parallel: like relative position encoding — a scalar
    relationship between every pair of tokens.
    coords: (N, 3) → (N, N) distance matrix (invariant under rotation)
    """
    diff = coords.unsqueeze(0) - coords.unsqueeze(1)   # (N, N, 3)
    return diff.norm(dim=-1)                            # (N, N)

# ── Model 1: naive MLP (NOT equivariant) ─────────────────────────────────────

class NaiveMLP(nn.Module):
    """
    NLP parallel: like a transformer with NO positional encoding —
    but worse, because it uses raw coordinates which break rotation symmetry.
    Input:  (N, 3) raw xyz coords
    Output: (N, 3) predicted coords   ← changes arbitrarily under rotation
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
            nn.Linear(32, 3)
        )

    def forward(self, coords):
        return self.net(coords)


# ── Model 2: SE(3)-equivariant attention (simplified) ────────────────────────

class SE3AttentionLayer(nn.Module):
    """
    NLP parallel: self-attention, but Q/K are built from DISTANCES
    (invariant scalars) not raw coordinates.

    Attention weights:  a_ij = softmax( -d_ij / sqrt(1) )
                        — invariant under rotation (distances don't change)

    Output update:      h_i = sum_j  a_ij * (x_j - x_i)
                        — equivariant: if you rotate all x, output rotates too

    This mirrors how NLP attention uses relative positions (scalar offsets)
    rather than absolute positions to stay permutation-equivariant.
    """
    def forward(self, coords):
        N = coords.shape[0]

        # ── invariant attention weights (NLP: attention logits are scalars) ──
        D = pairwise_distances(coords)          # (N, N) — rotation-invariant
        attn = torch.softmax(-D, dim=-1)        # (N, N)

        # ── equivariant update (NLP: contextual embedding update) ────────────
        # displacement vectors: (x_j - x_i) rotates with the molecule
        displacements = coords.unsqueeze(0) - coords.unsqueeze(1)  # (N,N,3)
        # weighted sum: equivariant because it's a linear combo of vectors
        updates = (attn.unsqueeze(-1) * displacements).sum(dim=1)  # (N, 3)

        return coords + updates   # residual update, stays equivariant

class SE3Model(nn.Module):
    """Stack two SE(3) attention layers."""
    def __init__(self):
        super().__init__()
        self.layer1 = SE3AttentionLayer()
        self.layer2 = SE3AttentionLayer()

    def forward(self, coords):
        return self.layer2(self.layer1(coords))


# ── Demo ─────────────────────────────────────────────────────────────────────

def run_demo():
    # 5 "nucleotides" as 3D points — pretend these are A, U, G, C, A
    tokens = ["A", "U", "G", "C", "A"]
    coords = torch.tensor([
        [1.0,  0.0,  0.0],
        [0.0,  1.5,  0.5],
        [-1.0, 0.5, -0.5],
        [0.5, -1.0,  1.0],
        [-0.5, -0.5, -1.0],
    ])

    R = rotation_matrix(axis="z", degrees=90)
    coords_rotated = apply_rotation(coords, R)

    mlp   = NaiveMLP()
    se3   = SE3Model()

    # ── Test 1: Naive MLP ────────────────────────────────────────────────────
    out_orig    = mlp(coords)
    out_rotated = mlp(coords_rotated)
    # If equivariant: out_rotated should == apply_rotation(out_orig, R)
    out_expected = apply_rotation(out_orig, R)
    mlp_error = (out_rotated - out_expected).norm().item()

    # ── Test 2: SE(3) model ──────────────────────────────────────────────────
    se3_orig    = se3(coords)
    se3_rotated = se3(coords_rotated)
    se3_expected = apply_rotation(se3_orig, R)
    se3_error = (se3_rotated - se3_expected).norm().item()

    # ── Test 3: Attention scores invariance (NLP parallel) ───────────────────
    D_orig    = pairwise_distances(coords)
    D_rotated = pairwise_distances(coords_rotated)
    dist_error = (D_orig - D_rotated).abs().max().item()

    # ── Print results ────────────────────────────────────────────────────────
    sep = "─" * 60

    print(f"\n{'SE(3) EQUIVARIANCE DEMO':^60}")
    print(f"{'NLP Class — Symmetry-Preserving Transformers':^60}\n")
    print(f"Tokens (nucleotides): {tokens}")
    print(f"Rotation: 90° around z-axis\n")
    print(sep)

    print("\n[1] NAIVE MLP  (NLP analogy: transformer using raw positions)")
    print(f"    Equivariance error: {mlp_error:.4f}")
    print(f"    → {'BROKEN ✗' if mlp_error > 0.1 else 'OK ✓'}"
          f"  (output changes arbitrarily when molecule rotates)")

    print("\n[2] SE(3) ATTENTION  (NLP analogy: attention on relative positions)")
    print(f"    Equivariance error: {se3_error:.6f}")
    print(f"    → {'OK ✓' if se3_error < 1e-4 else 'BROKEN ✗'}"
          f"  (output rotates exactly with molecule)")

    print("\n[3] ATTENTION SCORES — invariance check")
    print(f"    Distance matrix change after rotation: {dist_error:.2e}")
    print(f"    → {'INVARIANT ✓' if dist_error < 1e-5 else 'NOT invariant ✗'}")
    print(f"    NLP parallel: like attention logits being order-invariant\n")
    print(sep)

    print("\n── NLP CONCEPT MAP ──────────────────────────────────────────────")
    print("  Permutation equivariance  →  SE(3) equivariance")
    print("  Attention logit (scalar)  →  Pairwise distance (scalar, invariant)")
    print("  Contextual embedding      →  Updated 3D coordinate frame")
    print("  Raw token index           →  Raw (x,y,z) — both break symmetry")
    print("  Relative position bias    →  Distance-based attention weights")
    print(sep)

    return {
        "mlp_error": mlp_error,
        "se3_error": se3_error,
        "dist_invariant": dist_error < 1e-5
    }

if __name__ == "__main__":
    results = run_demo()
