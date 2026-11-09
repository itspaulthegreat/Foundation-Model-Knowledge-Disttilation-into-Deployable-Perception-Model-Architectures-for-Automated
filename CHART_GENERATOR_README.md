# Custom mIoU Validation Chart Generator

This script generates interactive HTML charts from JSON training logs to compare validation mIoU (mean Intersection over Union) across multiple experiments.

## Features

✨ **Interactive Charts**
- Zoom, pan, and hover over data points
- Real-time statistics (final mIoU, average, min/max)
- Multiple experiments on a single chart
- Responsive design works on all devices

📊 **Data Comparison**
- Compare experiments with different epoch counts
- Automatically handles missing data points
- Color-coded experiments for easy identification
- Detailed value table

## Installation

No special installation needed! Just Python 3 with standard library.

```bash
python3 plot_validation_miou.py --help
```

## Usage

### Basic Usage

```bash
# Compare 2 experiments
python3 plot_validation_miou.py \
    --experiments full_30 full_35 \
    --output my_chart.html

# Compare multiple experiments
python3 plot_validation_miou.py \
    --experiments full_30 full_35 full_11 full_28 \
    --output comparison.html \
    --title "My Experiments Comparison"
```

### Arguments

- `--experiments` (required): Space-separated list of experiment folder names
- `--base-dir` (optional): Base directory containing experiments (default: `./work_dirs_full/allepochs_4_BS_LATEST/ImageNet`)
- `--output` (optional): Output HTML file path (default: `miou_comparison.html`)
- `--title` (optional): Chart title (default: `Validation mIoU Comparison`)

### Examples

**Compare 2 experiments with custom title:**
```bash
python3 plot_validation_miou.py \
    --experiments full_30 full_35 \
    --title "Baseline vs Enhanced Model" \
    --output results/baseline_vs_enhanced.html
```

**Compare many experiments:**
```bash
python3 plot_validation_miou.py \
    --experiments full_11 full_28 full_30 full_35 full_36 full_37 \
    --title "Full Experiment Series" \
    --output full_series.html
```

**Use custom base directory:**
```bash
python3 plot_validation_miou.py \
    --experiments exp1 exp2 exp3 \
    --base-dir /path/to/experiments \
    --output chart.html
```

## How It Works

1. **Reads JSON logs**: Each experiment folder contains a `*.log.json` file with training logs
2. **Extracts validation entries**: Finds lines with `"mode": "val"` and `"mIoU"` fields
3. **Maps epochs to mIoU values**: Creates epoch → mIoU mapping for each experiment
4. **Generates interactive HTML**: Uses Chart.js library for visualization
5. **Saves file**: Creates a standalone HTML file that can be opened in any browser

## Log Format

The script expects JSON logs in this format:

```json
{"mode": "val", "epoch": 24, "iter": 6019, "lr": 1e-05, "mIoU": 29.91306}
```

Key fields:
- `"mode": "val"` - Identifies validation entries (training entries have `"mode": "train"`)
- `"epoch"`: Epoch number (1, 2, 3, ...)
- `"mIoU"`: Validation metric value

## Chart Features

### Interactive Elements
- **Hover**: See exact values when hovering over points
- **Legend**: Click legend items to toggle experiments on/off
- **Zoom**: Scroll to zoom, drag to pan
- **Legend Colors**: Each experiment has a unique color

### Statistics Panel
For each experiment, shows:
- **Final**: mIoU at the last epoch
- **Avg**: Average mIoU across all epochs
- **Max**: Maximum mIoU value
- **Min**: Minimum mIoU value
- **Epochs**: Total number of validation points

### Detailed Table
Shows all mIoU values with missing data indicated by "-"

## Output Files

The script creates a single `.html` file that includes:
- All CSS styling
- JavaScript code (Chart.js from CDN)
- Your data embedded in the file
- No external dependencies needed (except Chart.js from CDN)

## Browser Support

Works in all modern browsers:
- Chrome/Chromium
- Firefox
- Safari
- Edge

## Troubleshooting

**"No log file found"**
- Check experiment folder names match exactly
- Verify `*.log.json` files exist in experiment directories
- Check base directory path is correct

**"No validation data found"**
- Verify training ran and created validation entries
- Check log file contains entries with `"mode": "val"`

**Chart not displaying**
- Make sure you can access the internet (Chart.js loaded from CDN)
- Check browser console for errors
- Try opening HTML file with a different browser

## Examples

### Compare all full experiments:
```bash
python3 plot_validation_miou.py \
    --experiments full_11 full_28 full_30 full_35 \
    --title "All Full Experiments" \
    --output all_full.html
```

The output will show:
- `full_11`: 21 validation points (up to epoch 21)
- `full_28`: 30 validation points (up to epoch 30)
- `full_30`: 30 validation points (up to epoch 30)
- `full_35`: 24 validation points (up to epoch 24)

Each experiment plots with its own line and color, making it easy to compare trends across different training configurations.

## Tips

💡 **For best results:**
- Use descriptive experiment names for clarity
- Include meaningful titles in chart
- Save charts with descriptive filenames
- Open in a modern browser for best features

📈 **Interpreting Results:**
- Look for convergence patterns
- Compare final mIoU values
- Identify plateaus in training
- Find optimal stopping points
