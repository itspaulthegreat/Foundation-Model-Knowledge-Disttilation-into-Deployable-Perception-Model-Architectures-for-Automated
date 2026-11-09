#!/bin/bash
# Example commands for using the chart generator script

# Example 1: Compare two specific experiments
echo "Example 1: Compare two experiments"
echo "python3 plot_validation_miou.py --experiments full_30 full_35 --output full30_vs_full35.html --title 'Full30 vs Full35'"
echo

# Example 2: Compare all available experiments
echo "Example 2: Compare all experiments mentioned"
echo "python3 plot_validation_miou.py --experiments full_11 full_28 full_30 full_35 --output all_experiments.html --title 'All Full Experiments Comparison'"
echo

# Example 3: Generate chart with custom directory
echo "Example 3: Custom base directory"
echo "python3 plot_validation_miou.py \\"
echo "    --experiments exp1 exp2 exp3 \\"
echo "    --base-dir /custom/path/to/experiments \\"
echo "    --output my_chart.html \\"
echo "    --title 'Custom Experiments'"
echo

# Example 4: Quick baseline comparison
echo "Example 4: Baseline comparison"
echo "python3 plot_validation_miou.py --experiments full_11 full_30 --output baseline_comparison.html"
echo

# Uncomment below to run actual examples:

# Run Example 1
# python3 plot_validation_miou.py --experiments full_30 full_35 --output full30_vs_full35.html --title 'Full30 vs Full35'

# Run Example 2
# python3 plot_validation_miou.py --experiments full_11 full_28 full_30 full_35 --output all_experiments.html --title 'All Full Experiments Comparison'
