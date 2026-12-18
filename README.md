# OLMo-Fuzzy Attention

**Fuzzy Self-Attention in a Decoder-Only Language Model**

This repo implements and compares three attention mechanisms inside an OLMo-faithful
decoder-only architecture trained on WikiText-2:

| Mechanism | Similarity | Normalization | Learnable param |
|---|---|---|---|
| **Standard** | dot product | softmax (competitive) | — |
| **FSA-G** | L2 distance | Gaussian membership + defuzz (non-competitive) | σ per head |
| **FSA-T** | L2 distance | Triangular membership + defuzz (non-competitive) | w per head |

The architecture mirrors [AllenAI OLMo](https://github.com/allenai/OLMo):
RMSNorm, Rotary Position Embeddings (RoPE), SwiGLU FFN, no-bias projections, weight-tied embeddings.

---

## Results (WikiText-2, 10M params, 5 epochs)

| Variant | Best Val PPL | vs Standard |
|---|---|---|
| **FSA-G (Gaussian)** | **358.3** | −9.6 PPL (−2.6%) ✅ |
| Standard (baseline) | 367.9 | — |
| FSA-T (Triangular) | 376.1 | +8.2 PPL (+2.2%) ❌ |

![Summary](paper/figures/lm_summary.png)

---

## Repo Structure

```
olmo-fuzzy-attn/
├── attention/
│   ├── causal_standard.py          # Standard scaled dot-product causal attention
│   ├── causal_fuzzy_gaussian.py    # FSA-G: Gaussian membership, non-competitive defuzz
│   └── causal_fuzzy_triangular.py  # FSA-T: Triangular membership, hard-zero sparsity
├── models/
│   └── olmo_mini.py                # OLMo-faithful 10M decoder (RMSNorm, RoPE, SwiGLU)
├── experiments/
│   ├── lm_data.py                  # WikiText-2 word-level tokenizer + DataLoader
│   └── run_lm_experiment.py        # Training + evaluation loop
├── viz/
│   └── plot_lm.py                  # Comparison plots (PPL, loss, σ, bar chart)
├── configs/
│   └── olmo_mini.yaml              # Model + training hyperparameters
├── scripts/
│   └── run_all.sh                  # Run all three variants end-to-end
├── paper/
│   ├── olmo_fuzzy_lm.tex           # LaTeX paper (NeurIPS style)
│   ├── references.bib
│   └── figures/                    # Generated plots
└── results/lm/                     # Created at runtime
    ├── standard/metrics.csv
    ├── fuzzy_gaussian/metrics.csv
    └── fuzzy_triangular/metrics.csv
```

---

## Step-by-Step Reproduction

### 1. Clone and set up environment

```bash
git clone <repo-url>
cd olmo-fuzzy-attn

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Run all three experiments

```bash
bash scripts/run_all.sh
```

This runs standard → FSA-G → FSA-T sequentially, then generates all plots.
Estimated time: ~15–20 min on Apple MPS or NVIDIA GPU, ~60 min on CPU.

**Run one variant at a time:**

```bash
python -m experiments.run_lm_experiment --attn standard
python -m experiments.run_lm_experiment --attn fuzzy_gaussian
python -m experiments.run_lm_experiment --attn fuzzy_triangular
```

**Custom config or output directory:**

```bash
python -m experiments.run_lm_experiment \
  --attn fuzzy_gaussian \
  --config configs/olmo_mini.yaml \
  --output results/my_run
```

### 3. Generate comparison plots

```bash
python -m viz.plot_lm --results results/lm
```

Saves four PNGs to `results/lm/`:
- `lm_perplexity.png` — validation PPL curves
- `lm_loss.png` — train + val loss
- `lm_sigma.png` — learned σ / width per head
- `lm_summary.png` — 2×2 panel (all of the above + best-PPL bar)

---

## Configuration

Edit `configs/olmo_mini.yaml` to change model size or training settings:

```yaml
model:
  d_model: 256      # hidden dimension
  n_heads: 4        # attention heads (d_head = d_model / n_heads)
  n_layers: 4       # transformer blocks
  d_ffn: 512        # SwiGLU inner dim (~8/3 * d_model for OLMo scale)
  dropout: 0.1

training:
  batch_size: 64
  lr: 3.0e-4
  epochs: 5
  seq_len: 128
  grad_clip: 1.0
```

---

## Key Design Decisions

### Why zero-out (not -inf) for causal masking in FSA?

Standard attention uses `-inf` before softmax so masked positions get weight `exp(-inf) = 0`.
FSA normalises by `Σμ`, not softmax — setting to `-inf` before `exp(·)` would give `exp(-inf/2σ²) = 0` for Gaussian but would leave `NaN` gradients for triangular. Zeroing the membership directly is simpler and correct for both.

### Why RoPE works with L2 distance

RoPE applies an orthogonal (norm-preserving) rotation to Q and K at each position.
After RoPE, `‖q_i - k_j‖` encodes both semantic proximity and relative position, since
the rotation angle increases with position. Tokens that are semantically close *and* at
appropriate relative positions will naturally have smaller distance.

### Why FSA-T underperforms on LM

Triangular membership is exactly zero beyond learned width `w`. Language modelling requires
attending to subjects, pronouns, and referents that may appear many tokens back. FSA-T's
hard cutoff prunes this long-range context, while FSA-G's soft Gaussian tail preserves it.

---

## Paper

The companion paper `paper/olmo_fuzzy_lm.tex` can be compiled with:

```bash
cd paper
pdflatex olmo_fuzzy_lm
bibtex olmo_fuzzy_lm
pdflatex olmo_fuzzy_lm
pdflatex olmo_fuzzy_lm
```

Requires a LaTeX installation with the `neurips_2023` style file.
Download `neurips_2023.sty` from the [NeurIPS author kit](https://neurips.cc/Conferences/2023/PaperInformation/StyleFiles).

---

## Citation

If you use this code or the FSA approach, please cite the original FSA paper:

```bibtex
@techreport{ashour2024fsa,
  title  = {Fuzzy Self-Attention: Type-1 Gaussian and Triangular Membership Functions
            as Alternatives to Scaled Dot-Product Attention},
  author = {Ashour, Abdelelah},
  year   = {2024}
}
```
