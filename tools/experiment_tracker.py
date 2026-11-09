# ~/workspace/FlashOcc/tools/experiment_tracker.py

import json
from pathlib import Path
from datetime import datetime

class ExperimentTracker:
    def __init__(self, save_dir="experiment_logs"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
    
    def log_experiment(
        self,
        experiment_name: str,
        config_path: str,
        distillation_enabled: bool,
        distillation_loss_type: str = None,
        distillation_loss_weight: float = None,
        input_size: tuple = None,
        use_ufm_resize: bool = False,
        interpolation_mode: str = None,
        normalize_before_loss: bool = None,
        image_augmentation: bool = False,
        bev_augmentation: bool = False,
        dataset_type: str = "mini",
        total_samples: int = None,
        training_stage: str = "full",
        notes: str = "",
    ):
        """Log experiment configuration to JSON."""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        experiment_data = {
            "experiment_name": experiment_name,
            "timestamp": timestamp,
            "config_path": config_path,
            
            # Distillation settings
            "distillation": {
                "enabled": distillation_enabled,
                "loss_type": distillation_loss_type,
                "loss_weight": distillation_loss_weight,
                "normalize_before_loss": normalize_before_loss,
            },
            
            # Image preprocessing
            "preprocessing": {
                "input_size": input_size,
                "use_ufm_resize": use_ufm_resize,
                "interpolation_mode": interpolation_mode,
            },
            
            # Augmentation
            "augmentation": {
                "image_augmentation": image_augmentation,
                "bev_augmentation": bev_augmentation,
            },
            
            # Dataset info
            "dataset": {
                "type": dataset_type,
                "total_samples": total_samples,
            },
            
            # Training settings
            "training": {
                "stage": training_stage,
            },
            
            "notes": notes,
        }
        
        # Save to JSON
        save_path = self.save_dir / f"{experiment_name}_{timestamp}.json"
        with open(save_path, 'w') as f:
            json.dump(experiment_data, f, indent=2)
        
        print(f"📊 Experiment logged to: {save_path}")
        
        # Also append to master log
        master_log = self.save_dir / "all_experiments.jsonl"
        with open(master_log, 'a') as f:
            f.write(json.dumps(experiment_data) + '\n')
        
        return experiment_data
    
    def compare_experiments(self, exp1_name: str, exp2_name: str):
        """Compare two experiments side-by-side."""
        # Implementation for loading and comparing two experiment JSONs
        pass

# Usage example
if __name__ == "__main__":
    tracker = ExperimentTracker()
    
    # Example: Log baseline experiment
    tracker.log_experiment(
        experiment_name="mini_ufm_resize_baseline",
        config_path="projects/configs/flashocc/mini/flashocc-r50-mini-ufm-resize-baseline.py",
        distillation_enabled=False,
        input_size=(420, 560),
        use_ufm_resize=True,
        interpolation_mode="bilinear",
        image_augmentation=False,
        bev_augmentation=False,
        dataset_type="mini_train",
        total_samples=851,  # From your mini_train PKL
        notes="Baseline with UFM resize (no crop), no distillation"
    )