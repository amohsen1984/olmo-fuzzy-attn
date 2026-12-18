"""OLMo-Mini language modelling experiment.

Trains a tiny OLMo-faithful decoder on WikiText-2 with one of three attention
mechanisms (standard / FSA-G / FSA-T) and records per-epoch metrics.

Usage:
    python -m experiments.run_lm_experiment --attn standard  --output results/lm
    python -m experiments.run_lm_experiment --attn fuzzy_gaussian  --output results/lm
    python -m experiments.run_lm_experiment --attn fuzzy_triangular --output results/lm
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from attention.causal_standard          import StandardCausalAttention
from attention.causal_fuzzy_gaussian    import FuzzyGaussianCausal
from attention.causal_fuzzy_triangular  import FuzzyTriangularCausal
from experiments.lm_data                import get_lm_dataloaders
from models.olmo_mini                   import OLMoMini


ATTENTION_MAP = {
    "standard":        StandardCausalAttention,
    "fuzzy_gaussian":  FuzzyGaussianCausal,
    "fuzzy_triangular": FuzzyTriangularCausal,
}

DISPLAY_NAMES = {
    "standard":        "Standard (baseline)",
    "fuzzy_gaussian":  "FSA-G (Gaussian)",
    "fuzzy_triangular": "FSA-T (Triangular)",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ppl(loss: float) -> float:
    return math.exp(min(loss, 20.0))   # cap to avoid overflow in logs


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Training / evaluation loops
# ---------------------------------------------------------------------------

def train_epoch(model, loader, optimizer, device, grad_clip: float):
    model.train()
    total_loss, total_tokens = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        _, loss = model(x, targets=y)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        # Count non-pad tokens (pad idx = 0)
        n_tok = (y != 0).sum().item()
        total_loss   += loss.item() * n_tok
        total_tokens += n_tok
    return total_loss / max(total_tokens, 1)


@torch.no_grad()
def eval_epoch(model, loader, device):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        _, loss = model(x, targets=y)
        n_tok = (y != 0).sum().item()
        total_loss   += loss.item() * n_tok
        total_tokens += n_tok
    return total_loss / max(total_tokens, 1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(config_path: str, attn_type: str, output_dir: str):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    device = get_device()
    print(f"\n{'='*60}")
    print(f"  Variant : {DISPLAY_NAMES[attn_type]}")
    print(f"  Device  : {device}")
    print(f"{'='*60}")

    # --- Data ---
    train_loader, val_loader, vocab = get_lm_dataloaders(
        batch_size = cfg["training"]["batch_size"],
        seq_len    = cfg["training"]["seq_len"],
        min_freq   = cfg["dataset"]["min_freq"],
        seed       = cfg["seed"],
    )
    print(f"  Vocab   : {len(vocab):,} words")
    print(f"  Train   : {len(train_loader.dataset):,} chunks")
    print(f"  Val     : {len(val_loader.dataset):,} chunks")

    # --- Model ---
    model = OLMoMini(
        vocab_size  = len(vocab),
        d_model     = cfg["model"]["d_model"],
        n_heads     = cfg["model"]["n_heads"],
        n_layers    = cfg["model"]["n_layers"],
        d_ffn       = cfg["model"]["d_ffn"],
        max_seq_len = cfg["training"]["seq_len"] + 1,
        attn_cls    = ATTENTION_MAP[attn_type],
        dropout     = cfg["model"]["dropout"],
    ).to(device)
    print(f"  Params  : {model.n_params():,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=0.01,
    )

    out = Path(output_dir) / attn_type
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    header = "epoch,train_loss,train_ppl,val_loss,val_ppl,elapsed_s"
    print(f"\n  {'Epoch':>5} {'TrainLoss':>10} {'TrainPPL':>10} "
          f"{'ValLoss':>9} {'ValPPL':>9} {'Time(s)':>8}")
    print("  " + "-" * 55)

    with open(out / "metrics.csv", "w") as f:
        f.write(header + "\n")

    t0_total = time.time()
    for epoch in range(1, cfg["training"]["epochs"] + 1):
        t0 = time.time()
        tr_loss = train_epoch(model, train_loader, optimizer, device,
                              cfg["training"]["grad_clip"])
        vl_loss = eval_epoch(model, val_loader, device)
        elapsed = time.time() - t0

        row = dict(
            epoch=epoch,
            train_loss=round(tr_loss, 6),
            train_ppl=round(ppl(tr_loss), 4),
            val_loss=round(vl_loss, 6),
            val_ppl=round(ppl(vl_loss), 4),
            elapsed_s=round(elapsed, 1),
        )
        rows.append(row)

        print(f"  {epoch:>5} {tr_loss:>10.4f} {ppl(tr_loss):>10.2f} "
              f"{vl_loss:>9.4f} {ppl(vl_loss):>9.2f} {elapsed:>8.1f}s")

        with open(out / "metrics.csv", "a") as f:
            f.write(f"{epoch},{tr_loss:.6f},{ppl(tr_loss):.4f},"
                    f"{vl_loss:.6f},{ppl(vl_loss):.4f},{elapsed:.1f}\n")

    # Save model and learned fuzziness parameters
    torch.save(model.state_dict(), out / "model.pt")
    fuzzy_params = model.learned_sigmas()
    if fuzzy_params:
        with open(out / "fuzzy_params.json", "w") as f:
            json.dump(fuzzy_params, f, indent=2)
        print(f"\n  Learned σ/w per layer:")
        for layer, vals in fuzzy_params.items():
            vals_str = ", ".join(f"{v:.3f}" for v in vals)
            print(f"    {layer}: [{vals_str}]")

    total_time = time.time() - t0_total
    print(f"\n  Best val PPL : {min(r['val_ppl'] for r in rows):.2f}")
    print(f"  Total time   : {total_time:.1f}s")
    print(f"  Results saved → {out}/\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/olmo_mini.yaml")
    parser.add_argument("--attn",   choices=list(ATTENTION_MAP), required=True)
    parser.add_argument("--output", default="results/lm")
    args = parser.parse_args()
    run(args.config, args.attn, args.output)
