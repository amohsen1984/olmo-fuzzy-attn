#!/usr/bin/env bash
# Run all three attention variants on WikiText-2, then generate plots.
# Usage: bash scripts/run_all.sh [--config configs/olmo_mini.yaml] [--output results/lm]

set -e

CONFIG=${CONFIG:-configs/olmo_mini.yaml}
OUTPUT=${OUTPUT:-results/lm}

echo "============================================"
echo " OLMo-Fuzzy Attention — Full Comparison Run"
echo " Config : $CONFIG"
echo " Output : $OUTPUT"
echo "============================================"

python -m experiments.run_lm_experiment --config "$CONFIG" --attn standard        --output "$OUTPUT"
python -m experiments.run_lm_experiment --config "$CONFIG" --attn fuzzy_gaussian   --output "$OUTPUT"
python -m experiments.run_lm_experiment --config "$CONFIG" --attn fuzzy_triangular --output "$OUTPUT"

echo ""
echo "Generating comparison plots..."
python -m viz.plot_lm --results "$OUTPUT"

echo ""
echo "All done. Plots saved to $OUTPUT/"
