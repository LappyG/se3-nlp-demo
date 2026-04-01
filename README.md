# SE(3) Equivariance — NLP Lens

> **Symmetry-Preserving Transformers for RNA 3D Structure Prediction**  
> An interactive explainer mapping SE(3) equivariance to concepts you already know from NLP.

---

## The core idea in one sentence

Standard transformers are **permutation-equivariant** — shuffle tokens, shuffle outputs.  
SE(3) transformers are **rotation-equivariant** — rotate the molecule, rotate the output identically.  
Same *type* of symmetry. Different *group*.

---

## Repo structure

```
se3-nlp-demo/
├── demo/
│   ├── equivariance_demo.py      # core math, runnable CLI
│   └── index.html                # standalone interactive browser demo
├── tests/
│   └── test_equivariance.py      # unit tests — assert se3_error < 1e-5
├── slides/                       # presentation assets
└── README.md
```

---

## Quickstart

```bash
git clone https://github.com/LappyG/se3-nlp-demo
cd se3-nlp-demo
pip install torch numpy
python demo/equivariance_demo.py
```

Or just open `demo/index.html` in any browser — no install needed.

---

## NLP → SE(3) concept map

| NLP concept | SE(3) equivalent | Why it maps |
|---|---|---|
| Token | Nucleotide (A, U, G, C) | Discrete unit, 4-token vocab |
| Sentence | RNA sequence | Ordered string |
| Long-range dependency | Base pairing | Token 12 attends to token 187 |
| Permutation equivariance | SE(3) equivariance | Same symmetry, different group |
| Attention logit (scalar) | Pairwise distance (invariant) | Doesn't change under rotation |
| Contextual embedding | Updated 3D coordinate | One vector per token/nucleotide |
| Absolute token index | Raw (x,y,z) | Both break their respective symmetry |
| Relative position bias | Distance-based attention | Both preserve symmetry |

---

## What the demo proves

Three numbers. That's it.

| Test | Result | What it means |
|---|---|---|
| MLP equivariance error | ~0.55 | Raw coordinates break rotation symmetry |
| SE(3) equivariance error | 0.000000 | Distance-based attention preserves it exactly |
| Distance matrix change | 0.00e+00 | Attention scores are invariant — they don't see the rotation |

---

## Key equations

**Invariant** — value unchanged under rotation R:
```
f(R·x) = f(x)          ← pairwise distances, attention scores
```

**Equivariant** — output rotates with input:
```
f(R·x) = R·f(x)        ← 3D coordinates, contextual embeddings
```

---

## How SE(3) attention works

Instead of computing Q·Kᵀ from raw embeddings, attention weights are built from **pairwise distances** — scalars that don't change under rotation:

```python
D[i][j] = ||x_i - x_j||          # invariant
attn[i][j] = softmax(-D)[i][j]   # also invariant

# equivariant update — weighted sum of displacement vectors
h_i = sum_j ( attn[i][j] * (x_j - x_i) )
# if you rotate all x → h_i rotates the same way
```

The NLP parallel: relative position bias computes scalar offsets between token positions (invariant to permutation), not absolute indices (which break it).

---

## Background

This project grew out of an NLP class presentation on:
> *Symmetry-Preserving Transformers for RNA 3D Structure Prediction*

Related work:
- [SE(3)-Transformers — Fuchs et al., NeurIPS 2020](https://arxiv.org/abs/2006.10503)
- [RhoFold+ — RNA 3D structure prediction](https://github.com/ml4bio/RhoFold)
- [Lightweight RNA 3D folding under resource constraints — biorxiv 2025](https://biorxiv.org/content/10.1101/2025.06.19.660625v1)
- [lucidrains/se3-transformer-pytorch](https://github.com/lucidrains/se3-transformer-pytorch)

---

## Author

**Manan** · M.Tech AI, NIT Hamirpur · [github.com/LappyG](https://github.com/LappyG)
