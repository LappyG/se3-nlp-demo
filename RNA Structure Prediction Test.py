"""
Unit tests for SE(3) equivariance.

This is how real ML papers verify equivariance —
package the check as a pytest assertion.

Run:
    pip install pytest torch
    pytest tests/test_equivariance.py -v
"""

import math
import torch
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from demo.equivariance_demo import (
    NaiveMLP, SE3Model,
    rotation_matrix, rotate,
    pairwise_distances, equivariance_error
)

torch.manual_seed(42)

COORDS = torch.tensor([
    [ 1.0,  0.0,  0.0],
    [ 0.0,  1.5,  0.5],
    [-1.0,  0.5, -0.5],
    [ 0.5, -1.0,  1.0],
    [-0.5, -0.5, -1.0],
])

ROTATIONS = [
    ("z",  30), ("z",  90), ("z", 180), ("z", 270),
    ("y",  45), ("y", 135),
    ("x",  60), ("x", 300),
]

# ── Invariance tests ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("axis,deg", ROTATIONS)
def test_distances_are_invariant(axis, deg):
    """
    Pairwise distances must not change under any rotation.
    NLP parallel: attention logits must not change under permutation.
    """
    R = rotation_matrix(axis, deg)
    D_orig = pairwise_distances(COORDS)
    D_rot  = pairwise_distances(rotate(COORDS, R))
    err = (D_orig - D_rot).abs().max().item()
    assert err < 1e-5, f"Distance invariance broken: axis={axis} deg={deg} err={err:.2e}"

# ── Equivariance tests ────────────────────────────────────────────────────────

@pytest.mark.parametrize("axis,deg", ROTATIONS)
def test_se3_model_is_equivariant(axis, deg):
    """
    SE(3) model must satisfy f(R·x) = R·f(x) for all rotations.
    Error should be numerically zero (floating point tolerance).
    """
    model = SE3Model(depth=2)
    R = rotation_matrix(axis, deg)
    err = equivariance_error(model, COORDS, R)
    assert err < 1e-4, f"SE(3) equivariance broken: axis={axis} deg={deg} err={err:.2e}"

@pytest.mark.parametrize("axis,deg", ROTATIONS)
def test_naive_mlp_is_not_equivariant(axis, deg):
    """
    Naive MLP should FAIL equivariance — this is the expected failure mode.
    Confirms our baseline is meaningfully different from SE(3).
    """
    model = NaiveMLP()
    R = rotation_matrix(axis, deg)
    err = equivariance_error(model, COORDS, R)
    assert err > 0.01, f"MLP unexpectedly equivariant: axis={axis} deg={deg} err={err:.4f}"

# ── Composition test ──────────────────────────────────────────────────────────

def test_equivariance_composes():
    """
    Applying two rotations sequentially must equal their composition.
    R2(R1(x)) equivariance chain.
    """
    model = SE3Model(depth=2)
    R1 = rotation_matrix("z", 45)
    R2 = rotation_matrix("y", 60)
    R12 = R2 @ R1

    out_composed   = model(rotate(COORDS, R12))
    out_sequential = model(rotate(rotate(COORDS, R1), R2))
    err = (out_composed - out_sequential).norm().item()
    assert err < 1e-4, f"Composition failed: err={err:.2e}"

# ── Identity test ─────────────────────────────────────────────────────────────

def test_zero_rotation_is_identity():
    """0° rotation should change nothing."""
    model = SE3Model(depth=2)
    R = rotation_matrix("z", 0.0)
    err = equivariance_error(model, COORDS, R)
    assert err < 1e-6

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
