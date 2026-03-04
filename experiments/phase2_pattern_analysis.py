# # experiments/phase2_pattern_analysis.py
# """
# Phase 2: Analyze drift patterns across different types
# """

# import sys
# import os
# sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# import yaml
# import numpy as np
# import torch
# from pathlib import Path
# import logging
# from datetime import datetime
# import json

# from data.data_loader import DataLoaderFactory
# from data.synthetic_drift_generator import DriftGenerator
# from models.feature_extractor import FeatureExtractor
# from detection.driftlens_adapter import DriftLensAdapter
# from analysis.drift_patterns import DriftPatternAnalyzer
# from visualization.plots import DriftVisualizer
# import matplotlib.pyplot as plt
# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)

# def load_config():
#     """Load configuration from yaml file"""
#     config_path = Path(__file__).parent.parent / 'config.yaml'
#     with open(config_path, 'r') as f:
#         config = yaml.safe_load(f)
#     return config

# def run_pattern_analysis_experiment():
#     """Run Phase 2: Drift Pattern Analysis"""
    
#     logger.info("="*50)
#     logger.info("Starting Phase 2: Drift Pattern Analysis")
#     logger.info("="*50)
    
#     # Load configuration
#     config = load_config()
    
#     # Create output directory
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     exp_dir = Path(config['experiment']['output_dir']) / f'phase2_{timestamp}'
#     exp_dir.mkdir(parents=True, exist_ok=True)
    
#     # Save config
#     with open(exp_dir / 'config.yaml', 'w') as f:
#         yaml.dump(config, f)
    
#     # Initialize components
#     logger.info("Initializing components...")
#     data_loader_factory = DataLoaderFactory(config)
#     feature_extractor = FeatureExtractor(config)
#     drift_generator = DriftGenerator(config)
#     pattern_analyzer = DriftPatternAnalyzer(config)
#     visualizer = DriftVisualizer(config)
    
#     # Load data
#     logger.info("Loading dataset...")
#     train_loader, test_loader, class_names = data_loader_factory.get_data_loaders()
    
#     # Extract baseline features
#     logger.info("Extracting baseline features...")
#     baseline_features, baseline_labels = feature_extractor.extract_features(
#         train_loader, n_samples=5000
#     )
    
#     # Initialize DriftLens
#     driftlens = DriftLensAdapter(config)
#     driftlens.estimate_baseline(
#         baseline_features, 
#         baseline_labels,
#         n_classes=len(class_names)
#     )
    
#     # Test different drift patterns
#     patterns = ['sudden', 'incremental', 'periodic']
#     results = {}
    
#     for pattern in patterns:
#         logger.info(f"\nAnalyzing {pattern} drift pattern...")
        
#         # Generate drift based on pattern
#         if pattern == 'sudden':
#             for severity in config['data']['drift']['sudden']['severity_levels']:
#                 loader = drift_generator.create_drift_stream(
#                     test_loader.dataset,
#                     drift_type='sudden',
#                     change_point=500,
#                     severity=severity
#                 )
#                 features, labels = feature_extractor.extract_features(loader)
                
#                 # Detect drift
#                 detection_results = driftlens.detect_drift_online(features, labels)
                
#                 # Analyze pattern
#                 if detection_results['drift_scores']:
#                     pattern_analysis = pattern_analyzer.characterize_drift_type(
#                         detection_results['drift_scores']
#                     )
                    
#                     key = f"{pattern}_sev{severity}"
#                     results[key] = {
#                         'true_pattern': pattern,
#                         'detected_pattern': pattern_analysis['type'],
#                         'confidence_scores': pattern_analysis['confidence_scores'],
#                         'metrics': pattern_analysis,
#                         'drift_summary': driftlens.get_drift_summary()
#                     }
        
#         elif pattern == 'incremental':
#             for speed in config['data']['drift']['incremental']['speeds']:
#                 loader = drift_generator.create_drift_stream(
#                     test_loader.dataset,
#                     drift_type='incremental',
#                     start_point=500,
#                     speed=speed
#                 )
#                 features, labels = feature_extractor.extract_features(loader)
                
#                 detection_results = driftlens.detect_drift_online(features, labels)
                
#                 if detection_results['drift_scores']:
#                     pattern_analysis = pattern_analyzer.characterize_drift_type(
#                         detection_results['drift_scores']
#                     )
                    
#                     key = f"{pattern}_speed{speed}"
#                     results[key] = {
#                         'true_pattern': pattern,
#                         'detected_pattern': pattern_analysis['type'],
#                         'confidence_scores': pattern_analysis['confidence_scores'],
#                         'metrics': pattern_analysis,
#                         'drift_summary': driftlens.get_drift_summary()
#                     }
        
#         elif pattern == 'periodic':
#             for period in config['data']['drift']['periodic']['periods']:
#                 loader = drift_generator.create_drift_stream(
#                     test_loader.dataset,
#                     drift_type='periodic',
#                     period=period,
#                     amplitude=0.5
#                 )
#                 features, labels = feature_extractor.extract_features(loader)
                
#                 detection_results = driftlens.detect_drift_online(features, labels)
                
#                 if detection_results['drift_scores']:
#                     pattern_analysis = pattern_analyzer.characterize_drift_type(
#                         detection_results['drift_scores']
#                     )
                    
#                     key = f"{pattern}_period{period}"
#                     results[key] = {
#                         'true_pattern': pattern,
#                         'detected_pattern': pattern_analysis['type'],
#                         'confidence_scores': pattern_analysis['confidence_scores'],
#                         'metrics': pattern_analysis,
#                         'drift_summary': driftlens.get_drift_summary()
#                     }
                    
#                     # Generate visualization for this pattern
#                     fig = visualizer.plot_drift_pattern_analysis(
#                         detection_results['drift_scores'],
#                         pattern_analysis
#                     )
#                     fig.savefig(exp_dir / f'{key}_analysis.png')
#                     plt.close(fig)
    
#     # Calculate accuracy
#     correct = sum(1 for r in results.values() 
#                  if r['true_pattern'] == r['detected_pattern'])
#     accuracy = correct / len(results) if results else 0
    
#     # Save results
#     output = {
#         'accuracy': accuracy,
#         'correct_count': correct,
#         'total_count': len(results),
#         'results': results
#     }
    
#     with open(exp_dir / 'pattern_analysis_results.json', 'w') as f:
#         json.dump(output, f, indent=2, default=str)
    
#     # Create confusion matrix
#     patterns_list = ['sudden', 'incremental', 'periodic']
#     confusion = np.zeros((3, 3))
    
#     for r in results.values():
#         true_idx = patterns_list.index(r['true_pattern'])
#         pred_idx = patterns_list.index(r['detected_pattern'])
#         confusion[true_idx, pred_idx] += 1
    
#     # Plot confusion matrix
#     fig, ax = plt.subplots(figsize=(8, 6))
#     im = ax.imshow(confusion, cmap='Blues')
    
#     ax.set_xticks(range(3))
#     ax.set_yticks(range(3))
#     ax.set_xticklabels(patterns_list)
#     ax.set_yticklabels(patterns_list)
#     ax.set_xlabel('Predicted Pattern')
#     ax.set_ylabel('True Pattern')
#     ax.set_title(f'Pattern Classification Confusion Matrix\nAccuracy: {accuracy:.2%}')
    
#     # Add text annotations
#     for i in range(3):
#         for j in range(3):
#             text = ax.text(j, i, int(confusion[i, j]),
#                           ha="center", va="center", color="white" if confusion[i, j] > confusion.max()/2 else "black")
    
#     plt.colorbar(im)
#     plt.tight_layout()
#     plt.savefig(exp_dir / 'confusion_matrix.png', bbox_inches='tight')
#     plt.close()
    
#     logger.info(f"\nPattern Analysis Complete!")
#     logger.info(f"Accuracy: {accuracy:.2%} ({correct}/{len(results)})")
#     logger.info(f"Results saved to {exp_dir}")
    
#     return output

# if __name__ == "__main__":
#     import matplotlib.pyplot as plt
#     run_pattern_analysis_experiment()



"""
Phase 2: Drift Pattern Analysis (Stable Production Version)

This module:
- Generates different synthetic drift types
- Runs drift detection
- Classifies drift pattern type
- Evaluates classification accuracy
- Generates confusion matrix
"""

import sys
import os
from pathlib import Path
from datetime import datetime
import logging
import json
import yaml
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.data_loader import DataLoaderFactory
from data.synthetic_drift_generator import DriftGenerator
from models.feature_extractor import FeatureExtractor
from detection.driftlens_adapter import DriftLensAdapter
from analysis.drift_patterns import DriftPatternAnalyzer
from visualization.plots import DriftVisualizer


# ==========================================================
# Logging
# ==========================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger(__name__)


# ==========================================================
# Utilities
# ==========================================================

def load_config():
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def create_experiment_directory(config):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = Path(config["experiment"]["output_dir"]) / f"phase2_{timestamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    with open(exp_dir / "config.yaml", "w") as f:
        yaml.dump(config, f)

    return exp_dir


def unpack_data_loaders(data_factory):
    """
    Safely unpack loaders whether factory returns 3 or 4 values.
    """
    loaders = data_factory.get_data_loaders()

    if len(loaders) == 4:
        train_loader, val_loader, test_loader, class_names = loaders
    elif len(loaders) == 3:
        train_loader, test_loader, class_names = loaders
        val_loader = None
    else:
        raise ValueError("Unexpected number of values returned from get_data_loaders()")

    return train_loader, test_loader, class_names


def build_pattern_config(config):
    return {
        "sudden": [
            {"change_point": 500, "severity": s}
            for s in config["data"]["drift"]["sudden"]["severity_levels"]
        ],
        "incremental": [
            {"start_point": 500, "speed": sp}
            for sp in config["data"]["drift"]["incremental"]["speeds"]
        ],
        "periodic": [
            {"period": p, "amplitude": 0.5}
            for p in config["data"]["drift"]["periodic"]["periods"]
        ],
    }


# ==========================================================
# Core Evaluation
# ==========================================================

def evaluate_pattern(
    pattern_name,
    param_list,
    test_dataset,
    feature_extractor,
    drift_generator,
    pattern_analyzer,
    baseline_features,
    baseline_labels,
    class_names,
    config,
    visualizer,
    exp_dir,
):
    """
    Evaluate one drift pattern across parameter settings.
    """

    results = {}

    for params in param_list:
        logger.info(f"Evaluating {pattern_name} | Params: {params}")

        # Fresh driftlens instance (avoids reset issues)
        driftlens = DriftLensAdapter(config)
        driftlens.estimate_baseline(
            baseline_features,
            baseline_labels,
            n_classes=len(class_names),
        )

        loader = drift_generator.create_drift_stream(
            test_dataset,
            drift_type=pattern_name,
            **params
        )

        with torch.no_grad():
            features, labels = feature_extractor.extract_features(loader)

        detection = driftlens.detect_drift_online(features, labels)

        if not detection.get("drift_scores"):
            logger.warning("No drift scores produced. Skipping.")
            continue

        analysis = pattern_analyzer.characterize_drift_type(
            detection["drift_scores"]
        )

        key = f"{pattern_name}_{'_'.join([f'{k}{v}' for k, v in params.items()])}"

        results[key] = {
            "true_pattern": pattern_name,
            "detected_pattern": analysis.get("type", "unknown"),
            "confidence_scores": analysis.get("confidence_scores", {}),
            "metrics": analysis,
            "drift_summary": driftlens.get_drift_summary(),
        }

        # Optional plot
        fig = visualizer.plot_drift_pattern_analysis(
            detection["drift_scores"],
            analysis
        )
        fig.savefig(exp_dir / f"{key}.png", bbox_inches="tight")
        plt.close(fig)

    return results


# ==========================================================
# Confusion Matrix
# ==========================================================

def generate_confusion_matrix(results, exp_dir):

    pattern_labels = ["sudden", "incremental", "periodic"]
    matrix = np.zeros((3, 3))

    for r in results.values():
        if r["detected_pattern"] not in pattern_labels:
            continue

        true_idx = pattern_labels.index(r["true_pattern"])
        pred_idx = pattern_labels.index(r["detected_pattern"])
        matrix[true_idx, pred_idx] += 1

    total = matrix.sum()
    accuracy = np.trace(matrix) / total if total > 0 else 0

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(matrix)

    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(pattern_labels)
    ax.set_yticklabels(pattern_labels)
    ax.set_xlabel("Predicted Pattern")
    ax.set_ylabel("True Pattern")
    ax.set_title(f"Pattern Confusion Matrix\nAccuracy: {accuracy:.2%}")

    for i in range(3):
        for j in range(3):
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center")

    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(exp_dir / "confusion_matrix.png")
    plt.close()

    return accuracy


# ==========================================================
# Main
# ==========================================================

def run_pattern_analysis_experiment():

    logger.info("=" * 60)
    logger.info("PHASE 2: Drift Pattern Analysis")
    logger.info("=" * 60)

    config = load_config()
    exp_dir = create_experiment_directory(config)

    logger.info("Initializing components...")

    data_factory = DataLoaderFactory(config)
    feature_extractor = FeatureExtractor(config)
    drift_generator = DriftGenerator(config)
    pattern_analyzer = DriftPatternAnalyzer(config)
    visualizer = DriftVisualizer(config)

    logger.info("Loading dataset...")
    train_loader, test_loader, class_names = unpack_data_loaders(data_factory)

    logger.info("Extracting baseline features...")
    with torch.no_grad():
        baseline_features, baseline_labels = feature_extractor.extract_features(
            train_loader,
            n_samples=5000
        )

    pattern_configs = build_pattern_config(config)

    all_results = {}

    for pattern_name, param_list in pattern_configs.items():
        pattern_results = evaluate_pattern(
            pattern_name,
            param_list,
            test_loader.dataset,
            feature_extractor,
            drift_generator,
            pattern_analyzer,
            baseline_features,
            baseline_labels,
            class_names,
            config,
            visualizer,
            exp_dir,
        )
        all_results.update(pattern_results)

    accuracy = generate_confusion_matrix(all_results, exp_dir)

    output = {
        "accuracy": accuracy,
        "total_cases": len(all_results),
        "results": all_results,
    }

    with open(exp_dir / "pattern_analysis_results.json", "w") as f:
        json.dump(output, f, indent=2, default=str)

    logger.info(f"Completed. Accuracy: {accuracy:.2%}")
    logger.info(f"Results saved to: {exp_dir}")

    return output


if __name__ == "__main__":
    run_pattern_analysis_experiment()