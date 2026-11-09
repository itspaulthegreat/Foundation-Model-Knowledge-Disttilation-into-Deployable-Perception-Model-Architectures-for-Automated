#!/usr/bin/env python3
"""
Custom mIoU validation chart generator from JSON logs.

Generates an interactive HTML chart from validation logs.

Usage:
    python plot_validation_miou.py --experiments full_30 full_35 full_11 \
        --base-dir ./work_dirs_full/allepochs_4_BS_LATEST/ImageNet \
        --output ./miou_comparison.html \
        --title "mIoU Comparison"
"""

import json
import argparse
from pathlib import Path
from typing import Dict, List
import sys


def parse_log_file(log_path: Path) -> Dict[int, float]:
    """
    Parse JSON log file and extract validation mIoU by epoch.
    
    Returns:
        dict: {epoch: mIoU} mapping
    """
    miou_data = {}
    
    if not log_path.exists():
        print(f"Warning: Log file not found: {log_path}")
        return miou_data
    
    try:
        with open(log_path, 'r') as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                    # Only consider validation entries with mIoU
                    if entry.get('mode') == 'val' and 'mIoU' in entry:
                        epoch = entry['epoch']
                        miou = entry['mIoU']
                        miou_data[epoch] = miou
                except json.JSONDecodeError:
                    continue
    except Exception as e:
        print(f"Error reading {log_path}: {e}")
        return miou_data
    
    return miou_data


def find_log_file(exp_dir: Path) -> Path:
    """
    Find the JSON log file in an experiment directory.
    Looks for files matching pattern TIMESTAMP.log.json
    """
    json_files = list(exp_dir.glob('*.log.json'))
    if json_files:
        # Return the most recent/largest one
        return max(json_files, key=lambda p: p.stat().st_size)
    return None


def create_chart(
    experiments: List[str],
    base_dir: Path,
    output_path: Path = None,
    title: str = "Validation mIoU Comparison",
):
    """
    Create an interactive HTML chart comparing mIoU across multiple experiments.
    
    Args:
        experiments: List of experiment names (folder names)
        base_dir: Base directory containing experiment folders
        output_path: Where to save the chart. If None, uses default name
        title: Chart title
    """
    base_dir = Path(base_dir)
    
    if output_path is None:
        output_path = Path("miou_comparison.html")
    else:
        output_path = Path(output_path)
    
    # Collect data from all experiments
    all_data = {}
    
    for exp_name in experiments:
        exp_dir = base_dir / exp_name
        
        if not exp_dir.exists():
            print(f"Warning: Experiment directory not found: {exp_dir}")
            continue
        
        log_file = find_log_file(exp_dir)
        if not log_file:
            print(f"Warning: No log file found in {exp_dir}")
            continue
        
        print(f"Reading {exp_name} from {log_file.name}...")
        miou_data = parse_log_file(log_file)
        
        if miou_data:
            all_data[exp_name] = miou_data
            print(f"  Found {len(miou_data)} validation entries (epochs {min(miou_data.keys())}-{max(miou_data.keys())})")
        else:
            print(f"  No validation data found in {log_file.name}")
    
    if not all_data:
        print("Error: No data to plot!")
        return False
    
    # Generate color palette
    colors = [
        '#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8', 
        '#F7DC6F', '#BB8FCE', '#85C1E2', '#F8B4D4', '#A8D8EA',
        '#FF7675', '#5DADE2', '#F9E79F', '#D7BDE2', '#85C1E2'
    ]
    color_map = {exp: colors[i % len(colors)] for i, exp in enumerate(all_data.keys())}
    
    # Prepare data for Chart.js
    datasets = []
    all_epochs = sorted(set(e for data in all_data.values() for e in data.keys()))
    
    for exp_name in sorted(all_data.keys()):
        miou_data = all_data[exp_name]
        epochs = sorted(miou_data.keys())
        values = [miou_data[e] for e in epochs]
        
        datasets.append({
            'label': exp_name,
            'data': [(e, v) for e, v in zip(epochs, values)],
            'borderColor': color_map[exp_name],
            'backgroundColor': color_map[exp_name] + '20',  # Add transparency
            'epochs': epochs,
            'values': values
        })
    
    # Generate HTML
    html_content = generate_html(title, datasets, all_data)
    
    # Save file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(html_content)
    
    print(f"\nChart saved to: {output_path}")
    print(f"Open this file in a web browser to view the interactive chart.")
    
    return True


def generate_html(title: str, datasets: List[Dict], all_data: Dict) -> str:
    """
    Generate HTML with embedded Chart.js for interactive visualization.
    """
    # Build table with all values
    table_html = '<table border="1" cellpadding="8" style="border-collapse: collapse; margin-top: 20px;">\n'
    table_html += '<tr style="background-color: #f0f0f0;"><th>Epoch</th>'
    for exp_name in sorted(all_data.keys()):
        table_html += '<th>' + exp_name + '</th>'
    table_html += '</tr>\n'
    
    all_epochs = sorted(set(e for data in all_data.values() for e in data.keys()))
    for epoch in all_epochs:
        table_html += '<tr><td><strong>' + str(epoch) + '</strong></td>'
        for exp_name in sorted(all_data.keys()):
            miou_val = all_data[exp_name].get(epoch, None)
            if miou_val is not None:
                table_html += '<td>' + f'{miou_val:.5f}' + '</td>'
            else:
                table_html += '<td style="color: #ccc;">-</td>'
        table_html += '</tr>\n'
    table_html += '</table>'
    
    # Build datasets JSON for JavaScript
    datasets_json = '['
    for i, ds in enumerate(datasets):
        if i > 0:
            datasets_json += ','
        epochs_str = str(ds['epochs']).replace("'", "")
        values_str = str(ds['values'])
        datasets_json += '\n    { x: ' + epochs_str + ', y: ' + values_str + ', label: "' + ds['label'] + '", borderColor: "' + ds['borderColor'] + '", backgroundColor: "' + ds['backgroundColor'] + '" }'
    datasets_json += '\n]'
    
    html = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>""" + title + """</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js@3.9.1/dist/chart.min.js"></script>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 20px;
        }
        .container {
            background: white;
            border-radius: 12px;
            box-shadow: 0 10px 40px rgba(0, 0, 0, 0.3);
            padding: 30px;
            max-width: 1200px;
            width: 100%;
        }
        h1 {
            color: #333;
            margin-bottom: 10px;
            text-align: center;
        }
        .subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 30px;
            font-size: 14px;
        }
        .chart-container {
            position: relative;
            height: 500px;
            margin-bottom: 40px;
            background: #fafafa;
            padding: 20px;
            border-radius: 8px;
        }
        canvas {
            max-width: 100%;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 20px;
            font-size: 14px;
        }
        th, td {
            padding: 12px;
            text-align: right;
            border: 1px solid #ddd;
        }
        th {
            background-color: #667eea;
            color: white;
            font-weight: bold;
        }
        td {
            background-color: #f9f9f9;
        }
        tr:hover td {
            background-color: #f0f0f0;
        }
        td:first-child, th:first-child {
            text-align: left;
            font-weight: 500;
        }
        .legend {
            display: flex;
            justify-content: center;
            flex-wrap: wrap;
            gap: 20px;
            margin-top: 15px;
            font-size: 12px;
        }
        .legend-item {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .legend-color {
            width: 20px;
            height: 20px;
            border-radius: 3px;
            border: 2px solid;
        }
        .stats {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 15px;
            margin-top: 20px;
        }
        .stat-box {
            background: #f0f0f0;
            padding: 15px;
            border-radius: 8px;
            border-left: 4px solid #667eea;
        }
        .stat-label {
            font-size: 12px;
            color: #666;
            font-weight: 600;
        }
        .stat-value {
            font-size: 18px;
            font-weight: bold;
            color: #333;
            margin-top: 5px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>📊 """ + title + """</h1>
        <div class="subtitle">Interactive validation mIoU comparison across experiments</div>
        
        <div class="chart-container">
            <canvas id="myChart"></canvas>
        </div>
        
        <div class="legend" id="legend"></div>
        
        <div class="stats" id="stats"></div>
        
        <h3 style="margin-top: 30px; margin-bottom: 10px;">Detailed Values:</h3>
        """ + table_html + """
    </div>
    
    <script>
        const datasets = """ + datasets_json + """;
        
        // Create legend
        const legendDiv = document.getElementById('legend');
        datasets.forEach((ds, idx) => {
            const item = document.createElement('div');
            item.className = 'legend-item';
            const color = document.createElement('div');
            color.className = 'legend-color';
            color.style.borderColor = ds.borderColor;
            color.style.backgroundColor = ds.backgroundColor;
            const label = document.createElement('span');
            label.textContent = ds.label;
            item.appendChild(color);
            item.appendChild(label);
            legendDiv.appendChild(item);
        });
        
        // Calculate stats
        const statsDiv = document.getElementById('stats');
        datasets.forEach(ds => {
            const values = ds.y;
            const max = Math.max(...values);
            const min = Math.min(...values);
            const avg = (values.reduce((a, b) => a + b, 0) / values.length).toFixed(5);
            const lastVal = values[values.length - 1].toFixed(5);
            
            const statBox = document.createElement('div');
            statBox.className = 'stat-box';
            statBox.style.borderLeftColor = ds.borderColor;
            statBox.innerHTML = '<div class="stat-label">' + ds.label + '</div>' +
                '<div style="font-size: 12px; color: #666; margin-top: 8px;">' +
                'Final: <strong>' + lastVal + '</strong> | ' +
                'Avg: <strong>' + avg + '</strong><br>' +
                'Max: <strong>' + max.toFixed(5) + '</strong> | ' +
                'Min: <strong>' + min.toFixed(5) + '</strong> | ' +
                'Epochs: <strong>' + values.length + '</strong>' +
                '</div>';
            statsDiv.appendChild(statBox);
        });
        
        // Prepare data for Chart.js
        const chartDatasets = datasets.map((ds, idx) => ({
            label: ds.label,
            data: ds.x.map((epoch, i) => ({
                x: epoch,
                y: ds.y[i]
            })),
            borderColor: ds.borderColor,
            backgroundColor: ds.backgroundColor,
            fill: false,
            pointRadius: 4,
            pointHoverRadius: 6,
            pointBorderColor: ds.borderColor,
            pointBackgroundColor: 'white',
            pointBorderWidth: 2,
            borderWidth: 2.5,
            tension: 0.1
        }));
        
        // Create Chart
        const ctx = document.getElementById('myChart').getContext('2d');
        const chart = new Chart(ctx, {
            type: 'scatter',
            data: {
                datasets: chartDatasets
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'top',
                        labels: {
                            font: { size: 12 },
                            padding: 15,
                            usePointStyle: true
                        }
                    },
                    tooltip: {
                        backgroundColor: 'rgba(0, 0, 0, 0.8)',
                        padding: 12,
                        titleFont: { size: 14 },
                        bodyFont: { size: 13 },
                        callbacks: {
                            label: function(context) {
                                return context.dataset.label + ': ' + context.parsed.y.toFixed(5);
                            },
                            afterLabel: function(context) {
                                return 'Epoch: ' + context.parsed.x;
                            }
                        }
                    }
                },
                scales: {
                    x: {
                        type: 'linear',
                        position: 'bottom',
                        title: {
                            display: true,
                            text: 'Epoch',
                            font: { size: 14, weight: 'bold' }
                        },
                        ticks: {
                            stepSize: 1
                        }
                    },
                    y: {
                        title: {
                            display: true,
                            text: 'mIoU',
                            font: { size: 14, weight: 'bold' }
                        },
                        beginAtZero: false
                    }
                }
            }
        });
    </script>
</body>
</html>
"""
    return html


def main():
    parser = argparse.ArgumentParser(
        description='Generate mIoU validation charts from JSON logs'
    )
    parser.add_argument(
        '--experiments',
        nargs='+',
        required=True,
        help='List of experiment names to plot (e.g., full_30 full_35 full_11)'
    )
    parser.add_argument(
        '--base-dir',
        type=str,
        default='./work_dirs_full/allepochs_4_BS_LATEST/ImageNet',
        help='Base directory containing experiment folders'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='miou_comparison.html',
        help='Output file path for the chart (e.g., miou_comparison.html). Default: miou_comparison.html'
    )
    parser.add_argument(
        '--title',
        type=str,
        default='Validation mIoU Comparison',
        help='Chart title'
    )
    
    args = parser.parse_args()
    
    success = create_chart(
        experiments=args.experiments,
        base_dir=args.base_dir,
        output_path=args.output,
        title=args.title
    )
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
