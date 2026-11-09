# plot_training_logs.py

import json
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

def parse_log_file(log_file):
    """Parse the log file and extract training metrics."""
    data = defaultdict(list)
    
    with open(log_file, 'r') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line or not line.startswith('{'):
                continue
            
            try:
                entry = json.loads(line)
                
                # Skip metadata lines (env_info, config, seed, exp_name)
                if 'mode' not in entry:
                    # This is a metadata line (config/env_info/seed), skip it
                    continue
                
                # Only process training entries
                if entry.get('mode') != 'train':
                    continue
                
                epoch = entry.get('epoch', 0)
                iteration = entry.get('iter', 0)
                
                data['epoch'].append(epoch)
                data['iter'].append(iteration)
                data['lr'].append(entry.get('lr', 0))
                data['loss_occ'].append(entry.get('loss_occ', 0))
                data['loss'].append(entry.get('loss', 0))
                data['grad_norm'].append(entry.get('grad_norm', 0))
                data['time'].append(entry.get('time', 0))
                data['memory'].append(entry.get('memory', 0))
                
                # Handle distillation loss if present
                if 'loss_distill' in entry:
                    data['loss_distill'].append(entry['loss_distill'])
                
            except json.JSONDecodeError as e:
                # Skip malformed JSON lines (like truncated logs)
                if line_num <= 10:  # Only warn about early lines
                    print(f"⚠️  Skipping line {line_num}: Invalid JSON")
                continue
    
    # Recalculate global iterations
    if len(data['epoch']) > 0:
        epochs = np.array(data['epoch'])
        iters = np.array(data['iter'])
        
        # Find max iteration per epoch to calculate offset
        max_iter_per_epoch = {}
        for epoch, iter_val in zip(epochs, iters):
            if epoch not in max_iter_per_epoch:
                max_iter_per_epoch[epoch] = iter_val
            else:
                max_iter_per_epoch[epoch] = max(max_iter_per_epoch[epoch], iter_val)
        
        # Calculate global iteration
        global_iters = []
        for epoch, iter_val in zip(epochs, iters):
            offset = sum(max_iter_per_epoch.get(e, 0) for e in range(1, epoch))
            global_iters.append(offset + iter_val)
        
        data['global_iter'] = global_iters
    
    return data

def plot_training_curves(data, output_path, config):
    """Generate training curve plots."""
    
    # Determine grid layout based on available metrics
    has_distill = len(data.get('loss_distill', [])) > 0
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    x_axis = data['global_iter']
    epochs = np.array(data['epoch'])
    
    # Find epoch boundaries for vertical lines
    epoch_changes = []
    for i in range(1, len(epochs)):
        if epochs[i] != epochs[i-1]:
            epoch_changes.append(x_axis[i])
    
    # ========================================================================
    # Plot 1: Total Loss
    # ========================================================================
    ax = axes[0]
    ax.plot(x_axis, data['loss'], linewidth=1.5, color='#2E86AB', label='Total Loss')
    
    # Add epoch boundaries
    for epoch_start in epoch_changes:
        ax.axvline(epoch_start, color='gray', linestyle='--', alpha=0.3, linewidth=0.8)
    
    # Add epoch labels at top
    unique_epochs = sorted(set(epochs))
    for epoch in unique_epochs:
        epoch_mask = epochs == epoch
        epoch_iters = np.array(x_axis)[epoch_mask]
        if len(epoch_iters) > 0:
            mid_point = (epoch_iters[0] + epoch_iters[-1]) / 2
            ax.text(mid_point, ax.get_ylim()[1], f'E{epoch}', 
                   ha='center', va='bottom', fontsize=9, color='gray')
    
    ax.set_xlabel('Global Iteration', fontsize=11)
    ax.set_ylabel('Loss', fontsize=11)
    ax.set_title('Total Training Loss', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle=':')
    ax.legend()
    
    # ========================================================================
    # Plot 2: Occupancy Loss
    # ========================================================================
    ax = axes[1]
    ax.plot(x_axis, data['loss_occ'], linewidth=1.5, color='#A23B72', label='Occ Loss')
    
    for epoch_start in epoch_changes:
        ax.axvline(epoch_start, color='gray', linestyle='--', alpha=0.3, linewidth=0.8)
    
    for epoch in unique_epochs:
        epoch_mask = epochs == epoch
        epoch_iters = np.array(x_axis)[epoch_mask]
        if len(epoch_iters) > 0:
            mid_point = (epoch_iters[0] + epoch_iters[-1]) / 2
            ax.text(mid_point, ax.get_ylim()[1], f'E{epoch}', 
                   ha='center', va='bottom', fontsize=9, color='gray')
    
    ax.set_xlabel('Global Iteration', fontsize=11)
    ax.set_ylabel('Occupancy Loss', fontsize=11)
    ax.set_title('Occupancy Prediction Loss', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle=':')
    ax.legend()
    
    # ========================================================================
    # Plot 3: Distillation Loss (if available) OR Gradient Norm
    # ========================================================================
    ax = axes[2]
    if has_distill:
        ax.plot(x_axis[:len(data['loss_distill'])], data['loss_distill'], 
               linewidth=1.5, color='#F18F01', label='Distillation Loss')
        ax.set_ylabel('Distillation Loss', fontsize=11)
        ax.set_title('Feature Distillation Loss', fontsize=13, fontweight='bold')
    else:
        ax.plot(x_axis, data['grad_norm'], linewidth=1.5, color='#C73E1D', label='Grad Norm')
        ax.set_ylabel('Gradient Norm', fontsize=11)
        ax.set_title('Gradient Norm', fontsize=13, fontweight='bold')
    
    for epoch_start in epoch_changes:
        ax.axvline(epoch_start, color='gray', linestyle='--', alpha=0.3, linewidth=0.8)
    
    for epoch in unique_epochs:
        epoch_mask = epochs == epoch
        epoch_iters = np.array(x_axis)[epoch_mask]
        if len(epoch_iters) > 0:
            mid_point = (epoch_iters[0] + epoch_iters[-1]) / 2
            ax.text(mid_point, ax.get_ylim()[1], f'E{epoch}', 
                   ha='center', va='bottom', fontsize=9, color='gray')
    
    ax.set_xlabel('Global Iteration', fontsize=11)
    ax.grid(True, alpha=0.3, linestyle=':')
    ax.legend()
    
    # ========================================================================
    # Plot 4: Learning Rate
    # ========================================================================
    ax = axes[3]
    ax.plot(x_axis, data['lr'], linewidth=1.5, color='#06A77D', label='Learning Rate')
    
    for epoch_start in epoch_changes:
        ax.axvline(epoch_start, color='gray', linestyle='--', alpha=0.3, linewidth=0.8)
    
    for epoch in unique_epochs:
        epoch_mask = epochs == epoch
        epoch_iters = np.array(x_axis)[epoch_mask]
        if len(epoch_iters) > 0:
            mid_point = (epoch_iters[0] + epoch_iters[-1]) / 2
            ax.text(mid_point, ax.get_ylim()[1], f'E{epoch}', 
                   ha='center', va='bottom', fontsize=9, color='gray')
    
    ax.set_xlabel('Global Iteration', fontsize=11)
    ax.set_ylabel('Learning Rate', fontsize=11)
    ax.set_title('Learning Rate Schedule', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle=':')
    ax.legend()
    
    # Overall title
    experiment_name = config.get('experiment_name', 'Training Progress')
    fig.suptitle(f'{experiment_name}', fontsize=15, fontweight='bold', y=0.995)
    
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✅ Saved training curves to {output_path}")
    plt.close()

def plot_per_epoch_comparison(data, output_path):
    """Generate per-epoch loss comparison."""
    
    epochs = np.array(data['epoch'])
    losses = np.array(data['loss'])
    loss_occs = np.array(data['loss_occ'])
    
    unique_epochs = sorted(set(epochs))
    
    # Calculate statistics per epoch
    epoch_stats = {
        'epoch': [],
        'mean_loss': [],
        'min_loss': [],
        'max_loss': [],
        'final_loss': [],
        'mean_loss_occ': [],
    }
    
    for epoch in unique_epochs:
        mask = epochs == epoch
        epoch_losses = losses[mask]
        epoch_loss_occs = loss_occs[mask]
        
        epoch_stats['epoch'].append(epoch)
        epoch_stats['mean_loss'].append(np.mean(epoch_losses))
        epoch_stats['min_loss'].append(np.min(epoch_losses))
        epoch_stats['max_loss'].append(np.max(epoch_losses))
        epoch_stats['final_loss'].append(epoch_losses[-1])
        epoch_stats['mean_loss_occ'].append(np.mean(epoch_loss_occs))
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # ========================================================================
    # Plot 1: Loss progression per epoch
    # ========================================================================
    ax1.plot(epoch_stats['epoch'], epoch_stats['mean_loss'], 
            marker='o', linewidth=2, markersize=6, color='#2E86AB', label='Mean Loss')
    ax1.plot(epoch_stats['epoch'], epoch_stats['final_loss'], 
            marker='s', linewidth=2, markersize=5, color='#A23B72', 
            linestyle='--', label='Final Loss')
    ax1.fill_between(epoch_stats['epoch'], 
                     epoch_stats['min_loss'], 
                     epoch_stats['max_loss'], 
                     alpha=0.2, color='#2E86AB', label='Min-Max Range')
    
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Loss', fontsize=11)
    ax1.set_title('Loss per Epoch', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle=':')
    ax1.legend()
    ax1.set_xticks(epoch_stats['epoch'])
    
    # ========================================================================
    # Plot 2: Occupancy loss per epoch
    # ========================================================================
    ax2.bar(epoch_stats['epoch'], epoch_stats['mean_loss_occ'], 
           color='#06A77D', alpha=0.7, edgecolor='black')
    
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('Mean Occupancy Loss', fontsize=11)
    ax2.set_title('Occupancy Loss per Epoch', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle=':', axis='y')
    ax2.set_xticks(epoch_stats['epoch'])
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✅ Saved per-epoch comparison to {output_path}")
    plt.close()

def print_summary_statistics(data):
    """Print summary statistics."""
    
    print("\n" + "="*60)
    print("📊 TRAINING SUMMARY STATISTICS")
    print("="*60)
    
    epochs = np.array(data['epoch'])
    losses = np.array(data['loss'])
    loss_occs = np.array(data['loss_occ'])
    
    unique_epochs = sorted(set(epochs))
    
    print(f"\n🔹 Total Epochs: {len(unique_epochs)}")
    print(f"🔹 Total Iterations: {len(losses)}")
    
    print(f"\n📉 LOSS STATISTICS:")
    print(f"   Initial Loss: {losses[0]:.4f}")
    print(f"   Final Loss:   {losses[-1]:.4f}")
    print(f"   Min Loss:     {losses.min():.4f}")
    print(f"   Mean Loss:    {losses.mean():.4f}")
    print(f"   Reduction:    {((losses[0] - losses[-1]) / losses[0] * 100):.2f}%")
    
    print(f"\n📉 OCCUPANCY LOSS:")
    print(f"   Initial:  {loss_occs[0]:.4f}")
    print(f"   Final:    {loss_occs[-1]:.4f}")
    print(f"   Min:      {loss_occs.min():.4f}")
    print(f"   Mean:     {loss_occs.mean():.4f}")
    
    if 'loss_distill' in data and len(data['loss_distill']) > 0:
        distill = np.array(data['loss_distill'])
        print(f"\n📉 DISTILLATION LOSS:")
        print(f"   Initial:  {distill[0]:.4f}")
        print(f"   Final:    {distill[-1]:.4f}")
        print(f"   Min:      {distill.min():.4f}")
        print(f"   Mean:     {distill.mean():.4f}")
    
    print(f"\n📊 PER-EPOCH FINAL LOSSES:")
    for epoch in unique_epochs:
        mask = epochs == epoch
        epoch_losses = losses[mask]
        print(f"   Epoch {epoch}: {epoch_losses[-1]:.4f}")
    
    print("="*60 + "\n")

def main():
    parser = argparse.ArgumentParser(description='Plot FlashOcc training logs')
    parser.add_argument('log_file', type=str, help='Path to log file (e.g., 20250121_123456.log)')
    parser.add_argument('--output-dir', type=str, default=None, 
                       help='Output directory for plots (default: same as log file)')
    parser.add_argument('--experiment-name', type=str, default=None,
                       help='Experiment name for plot title')
    parser.add_argument('--format', type=str, default='png', choices=['png', 'pdf', 'svg'],
                       help='Output format for plots')
    
    args = parser.parse_args()
    
    log_file = Path(args.log_file)
    
    if not log_file.exists():
        print(f"❌ Log file not found: {log_file}")
        return
    
    # Determine output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = log_file.parent
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Determine experiment name
    if args.experiment_name:
        experiment_name = args.experiment_name
    else:
        # Extract from path (e.g., work_dirs/flashocc-r50-full)
        if 'work_dirs' in log_file.parts or 'work_dirs_full' in log_file.parts:
            for part in log_file.parts:
                if 'work_dirs' in part:
                    idx = log_file.parts.index(part)
                    if idx + 1 < len(log_file.parts):
                        experiment_name = log_file.parts[idx + 1]
                        break
            else:
                experiment_name = 'Training Progress'
        else:
            experiment_name = 'Training Progress'
    
    print(f"\n📖 Parsing log file: {log_file}")
    data = parse_log_file(log_file)
    
    if len(data['epoch']) == 0:
        print("❌ No training data found in log file!")
        return
    
    print(f"✅ Found {len(data['epoch'])} training iterations")
    
    # Print summary
    print_summary_statistics(data)
    
    # Generate plots
    config = {'experiment_name': experiment_name}
    
    # Main training curves
    output_path = output_dir / f"training_curves.{args.format}"
    plot_training_curves(data, output_path, config)
    
    # Per-epoch comparison
    output_path = output_dir / f"epoch_comparison.{args.format}"
    plot_per_epoch_comparison(data, output_path)
    
    print(f"\n✅ All plots saved to: {output_dir}\n")

if __name__ == '__main__':
    main()