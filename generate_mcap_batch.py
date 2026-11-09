#!/usr/bin/env python
"""
Batch MCAP generator for all configs in ImageNet folder.
Generates epoch 21 and/or 24 MCAPSs for each config.
Runs in parallel (2 jobs default).
"""
import os
import glob
import subprocess
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from datetime import datetime

# Config
IMAGENET_DIR = "work_dirs_full/allepochs_4_BS_LATEST/ImageNet"
OUTPUT_DIR = "vis/mcap_export_epoch21_24"
SCENE = "scene-0103"
DATASET = "full"
MAX_WORKERS = 1  # Reduced to 1 worker to avoid GPU contention

def get_config_number(dirname):
    """Extract config id from directory name (e.g. 'full_42' -> '42', 'full_0E' -> '0E')."""
    parts = dirname.split('_')
    if len(parts) >= 2 and parts[0] == 'full':
        return parts[1]
    return None

def find_config_file(work_dir):
    """Find the .py config file in the work directory."""
    py_files = glob.glob(os.path.join(work_dir, '*.py'))
    if py_files:
        return py_files[0]  # Return first .py file found
    return None

def check_epochs(work_dir):
    """Return list of epochs (21, 24) that exist in this work_dir."""
    epochs = []
    for ep in [21, 24]:
        ckpt = os.path.join(work_dir, f'epoch_{ep}_ema.pth')
        if os.path.exists(ckpt):
            epochs.append(ep)
    return epochs

def generate_mcap(config_num, work_dir, epoch, config_file):
    """Generate a single MCAP file."""
    if config_file is None:
        return False, f"config_{config_num}_ep{epoch}: No config file found"
    
    weights = os.path.join(work_dir, f'epoch_{epoch}_ema.pth')
    output_file = os.path.join(OUTPUT_DIR, f'config_{config_num}_epoch{epoch}.mcap')
    output_candidates = [output_file, f'{output_file[:-5]}_{SCENE}.mcap']
    
    cmd = [
        'python', 'tools/vis_occ_mcap.py',
        '--config', config_file,
        '--weights', weights,
        '--out', output_file,
        '--dataset', DATASET,
        '--scene', SCENE,
    ]
    
    try:
        env = os.environ.copy()
        env['CUDA_LAUNCH_BLOCKING'] = '1'
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=3600,  # 1 hour timeout per job
            env=env
        )
        
        existing_output = next((path for path in output_candidates if os.path.exists(path)), None)
        if result.returncode == 0 and existing_output is not None:
            size_mb = os.path.getsize(existing_output) / (1024 * 1024)
            return True, f"config_{config_num}_ep{epoch}: {size_mb:.1f} MB ✓"
        else:
            # Get last few lines of stderr for better error context
            err_lines = result.stderr.split('\n') if result.stderr else []
            err_msg = '\n'.join([l for l in err_lines if l.strip()][-3:]) if err_lines else "Unknown error"
            return False, f"config_{config_num}_ep{epoch}: {err_msg}"
    except subprocess.TimeoutExpired:
        return False, f"config_{config_num}_ep{epoch}: TIMEOUT"
    except Exception as e:
        return False, f"config_{config_num}_ep{epoch}: {str(e)}"

def main():
    print(f"[{datetime.now().strftime('%H:%M:%S')}] MCAP Batch Generator")
    print(f"  ImageNet: {IMAGENET_DIR}")
    print(f"  Output:   {OUTPUT_DIR}")
    print(f"  Scene:    {SCENE}")
    print(f"  Workers:  {MAX_WORKERS}")
    print()
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Scan ImageNet folder
    if not os.path.exists(IMAGENET_DIR):
        print(f"ERROR: {IMAGENET_DIR} not found")
        sys.exit(1)
    
    work_dirs = sorted([
        d for d in os.listdir(IMAGENET_DIR)
        if os.path.isdir(os.path.join(IMAGENET_DIR, d)) and d.startswith('full_')
    ])
    
    # Build job list
    jobs = []
    for dirname in work_dirs:
        config_num = get_config_number(dirname)
        if config_num is None:
            continue
        
        work_dir = os.path.join(IMAGENET_DIR, dirname)
        config_file = find_config_file(work_dir)
        epochs = check_epochs(work_dir)
        
        if not epochs:
            print(f"config_{config_num}: No epoch 21/24 found")
            continue
        
        for epoch in epochs:
            jobs.append((config_num, work_dir, epoch, config_file))
    
    print(f"Found {len(jobs)} jobs to process:")
    for cfg_num, _, ep, _ in jobs:
        print(f"  config_{cfg_num} epoch_{ep}")
    print()
    
    # Run jobs in parallel
    completed = 0
    failed = 0
    results = []
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(generate_mcap, cfg_num, work_dir, epoch, cfg_file): (cfg_num, epoch)
            for cfg_num, work_dir, epoch, cfg_file in jobs
        }
        
        for future in as_completed(futures):
            cfg_num, epoch = futures[future]
            success, msg = future.result()
            results.append((cfg_num, epoch, success, msg))
            
            if success:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] ✓ {msg}")
                completed += 1
            else:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] ✗ {msg}")
                failed += 1
    
    # Summary
    print()
    print("=" * 60)
    print(f"SUMMARY: {completed} succeeded, {failed} failed")
    print(f"Output folder: {OUTPUT_DIR}/")
    print(f"Total MCAPSs: {len(glob.glob(os.path.join(OUTPUT_DIR, '*.mcap')))}")
    print("=" * 60)
    
    return 0 if failed == 0 else 1

if __name__ == '__main__':
    sys.exit(main())
