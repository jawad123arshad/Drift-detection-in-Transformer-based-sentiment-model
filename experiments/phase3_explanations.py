# # # experiments/phase3_explanations.py
# """
# Phase 3: Explainable Drift Detection Module
# """

# import sys
# import os
# sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# import yaml
# import numpy as np
# from pathlib import Path
# import logging
# from datetime import datetime
# import json
# import matplotlib.pyplot as plt

# from data.data_loader import DataLoaderFactory
# from data.synthetic_drift_generator import DriftGenerator
# from models.feature_extractor import FeatureExtractor
# from detection.driftlens_adapter import DriftLensAdapter
# from analysis.explanation_module import DriftExplainer
# from visualization.plots import DriftVisualizer

# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)

# def load_config():
#     """Load configuration from yaml file"""
#     config_path = Path(__file__).parent.parent / 'config.yaml'
#     with open(config_path, 'r') as f:
#         config = yaml.safe_load(f)
#     return config

# def run_explanation_experiment():
#     """Run Phase 3: Explainable Drift Detection"""
    
#     logger.info("="*50)
#     logger.info("Starting Phase 3: Explainable Drift Detection")
#     logger.info("="*50)
    
#     # Load configuration
#     config = load_config()
    
#     # Create output directory
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     exp_dir = Path(config['experiment']['output_dir']) / f'phase3_{timestamp}'
#     exp_dir.mkdir(parents=True, exist_ok=True)
    
#     # Save config
#     with open(exp_dir / 'config.yaml', 'w') as f:
#         yaml.dump(config, f)
    
#     # Initialize components
#     logger.info("Initializing components...")
#     data_loader_factory = DataLoaderFactory(config)
#     feature_extractor = FeatureExtractor(config)
#     drift_generator = DriftGenerator(config)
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
    
#     # Initialize explainer
#     explainer = DriftExplainer(config, class_names)
    
#     # Generate a drift scenario (sudden drift for demonstration)
#     logger.info("Generating sudden drift scenario...")
#     drifted_loader = drift_generator.create_drift_stream(
#         test_loader.dataset,
#         drift_type='sudden',
#         change_point=500,
#         severity=0.7
#     )
    
#     # Extract features
#     drifted_features, drifted_labels = feature_extractor.extract_features(
#         drifted_loader
#     )
    
#     # Detect drift
#     logger.info("Running drift detection...")
#     detection_results = driftlens.detect_drift_online(
#         drifted_features, drifted_labels
#     )
    
#     if not detection_results['drift_scores']:
#         logger.error("No drift scores generated!")
#         return
    
#     # Generate explanation
#     logger.info("Generating explanations...")
    
#     # Get baseline distribution for comparison
#     baseline_sample = np.random.choice(
#         len(baseline_labels), 
#         size=min(len(drifted_labels), len(baseline_labels)), 
#         replace=False
#     )
#     baseline_sample_labels = baseline_labels[baseline_sample]
    
#     # Generate explanation
#     explanation = explainer.explain_drift(
#         drift_scores=detection_results['drift_scores'],
#         per_label_distances=detection_results['per_label_distances'],
#         baseline_labels=baseline_sample_labels,
#         window_labels=drifted_labels[:len(baseline_sample_labels)],
#         top_k=5
#     )
    
#     # Prepare visual data
#     visual_data = explainer.get_visual_explanation(
#         detection_results['drift_scores'],
#         detection_results['per_label_distances']
#     )
    
#     # Create explanation dashboard
#     logger.info("Creating explanation dashboard...")
#     fig = visualizer.create_explanation_dashboard(
#         visual_data, explanation
#     )
#     fig.savefig(exp_dir / 'explanation_dashboard.png', bbox_inches='tight')
#     plt.close(fig)
    
#     # Create per-label drift plot
#     if visual_data['label_time_series']:
#         fig = visualizer.plot_per_label_drift(
#             visual_data['timestamps'],
#             visual_data['label_time_series'],
#             title="Per-Label Drift Distances - Sudden Drift"
#         )
#         fig.savefig(exp_dir / 'per_label_drift.png', bbox_inches='tight')
#         plt.close(fig)
    
#     # Create drift heatmap
#     fig = visualizer.plot_drift_heatmap(
#         detection_results['per_label_distances'],
#         class_names,
#         title="Drift Distance Heatmap - Sudden Drift"
#     )
#     fig.savefig(exp_dir / 'drift_heatmap.png', bbox_inches='tight')
#     plt.close(fig)
    
#     # Save explanation to file - FIXED with UTF-8 encoding
#     with open(exp_dir / 'explanation.txt', 'w', encoding='utf-8') as f:
#         f.write(explanation['explanation'])
    
#     # Save detailed results
#     results = {
#         'explanation': explanation,
#         'drift_summary': driftlens.get_drift_summary(),
#         'detection_results': {
#             'drift_scores': detection_results['drift_scores'][:10],  # First 10
#             'per_label_distances': {
#                 str(k): v[:10] for k, v in detection_results['per_label_distances'].items()
#             }
#         }
#     }
    
#     with open(exp_dir / 'explanation_results.json', 'w') as f:
#         json.dump(results, f, indent=2, default=str)
    
#     # Print explanation
#     print("\n" + "="*50)
#     print("DRIFT EXPLANATION")
#     print("="*50)
#     print(explanation['explanation'])
    
#     print("\n" + "="*50)
#     print("DETAILED ANALYSIS")
#     print("="*50)
#     print(f"\nMost affected classes:")
#     for class_name, score in explanation['most_affected_classes']:
#         print(f"  • {class_name}: {score:.3f}")
    
#     print(f"\nDistribution changes:")
#     for change in explanation['distribution_changes']:
#         print(f"  • {change['class']}: {change['direction']} by {change['change_pct']:.1f}%")
    
#     print(f"\nSeverity: {explanation['drift_severity']}")
#     print(f"Confidence: {explanation['confidence']:.1%}")
    
#     logger.info(f"\nExplanation complete! Results saved to {exp_dir}")
    
#     return results

# if __name__ == "__main__":
#     run_explanation_experiment()

"""
Phase 3: Explainable Drift Detection Module
Production-Ready Version (Stable + Error Safe)
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import numpy as np
from pathlib import Path
import logging
from datetime import datetime
import json
import matplotlib.pyplot as plt

from data.data_loader import DataLoaderFactory
from data.synthetic_drift_generator import DriftGenerator
from models.feature_extractor import FeatureExtractor
from detection.driftlens_adapter import DriftLensAdapter
from analysis.explanation_module import DriftExplainer
from visualization.plots import DriftVisualizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ==========================================================
# CONFIG LOADER
# ==========================================================

def load_config():
    """Load configuration from yaml file"""
    config_path = Path(__file__).parent.parent / "config.yaml"

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at {config_path}")

    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ==========================================================
# MAIN PHASE 3 FUNCTION
# ==========================================================

def run_explanation_experiment():
    """Run Phase 3: Explainable Drift Detection"""

    logger.info("=" * 60)
    logger.info("Starting Phase 3: Explainable Drift Detection")
    logger.info("=" * 60)

    config = load_config()

    # Create experiment directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = Path(config["experiment"]["output_dir"]) / f"phase3_{timestamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    with open(exp_dir / "config.yaml", "w") as f:
        yaml.dump(config, f)

    # ------------------------------------------------------
    # Initialize Components
    # ------------------------------------------------------

    logger.info("Initializing components...")
    data_loader_factory = DataLoaderFactory(config)
    feature_extractor = FeatureExtractor(config)
    drift_generator = DriftGenerator(config)
    visualizer = DriftVisualizer(config)

    # ------------------------------------------------------
    # Load Data (FIXED UNPACKING ERROR)
    # ------------------------------------------------------

    logger.info("Loading dataset...")
    train_loader, val_loader, test_loader, class_names = (
        data_loader_factory.get_data_loaders()
    )

    # ------------------------------------------------------
    # Extract Baseline Features
    # ------------------------------------------------------

    logger.info("Extracting baseline features...")
    baseline_features, baseline_labels = feature_extractor.extract_features(
        train_loader, n_samples=5000
    )

    # ------------------------------------------------------
    # Initialize DriftLens
    # ------------------------------------------------------

    driftlens = DriftLensAdapter(config)
    driftlens.estimate_baseline(
        baseline_features,
        baseline_labels,
        n_classes=len(class_names),
    )

    # ------------------------------------------------------
    # Initialize Explainer
    # ------------------------------------------------------

    explainer = DriftExplainer(config, class_names)

    # ------------------------------------------------------
    # Generate Drift Scenario
    # ------------------------------------------------------

    logger.info("Generating sudden drift scenario...")
    drifted_loader = drift_generator.create_drift_stream(
        test_loader.dataset,
        drift_type="sudden",
        change_point=500,
        severity=0.7,
    )

    drifted_features, drifted_labels = feature_extractor.extract_features(
        drifted_loader
    )

    # ------------------------------------------------------
    # Detect Drift
    # ------------------------------------------------------

    logger.info("Running drift detection...")
    detection_results = driftlens.detect_drift_online(
        drifted_features, drifted_labels
    )

    if not detection_results.get("drift_scores"):
        logger.error("No drift scores generated!")
        return None

    # ------------------------------------------------------
    # Generate Explanation (FIXED top_k error)
    # ------------------------------------------------------

    logger.info("Generating explanations...")

    baseline_sample = np.random.choice(
        len(baseline_labels),
        size=min(len(drifted_labels), len(baseline_labels)),
        replace=False,
    )

    baseline_sample_labels = baseline_labels[baseline_sample]

    explanation = explainer.explain_drift(
        drift_scores=detection_results["drift_scores"],
        per_label_distances=detection_results["per_label_distances"],
        baseline_labels=baseline_sample_labels,
        window_labels=drifted_labels[: len(baseline_sample_labels)],
    )

    # ------------------------------------------------------
    # Visualization (SAFE)
    # ------------------------------------------------------

    logger.info("Creating explanation dashboard...")

    try:
        if hasattr(explainer, "get_visual_explanation"):
            visual_data = explainer.get_visual_explanation(
                detection_results["drift_scores"],
                detection_results["per_label_distances"],
            )
        else:
            visual_data = {}

        if visual_data:
            fig = visualizer.create_explanation_dashboard(
                visual_data, explanation
            )
            fig.savefig(exp_dir / "explanation_dashboard.png", bbox_inches="tight")
            plt.close(fig)

    except Exception as e:
        logger.warning(f"Visualization failed: {e}")

    # ------------------------------------------------------
    # Save Results
    # ------------------------------------------------------

    with open(exp_dir / "explanation.txt", "w", encoding="utf-8") as f:
        f.write(explanation["explanation"])

    results = {
        "explanation": explanation,
        "drift_summary": driftlens.get_drift_summary(),
        "detection_results": {
            "drift_scores": detection_results["drift_scores"][:10],
            "per_label_distances": {
                str(k): v[:10]
                for k, v in detection_results["per_label_distances"].items()
            },
        },
    }

    with open(exp_dir / "explanation_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    # ------------------------------------------------------
    # Console Output
    # ------------------------------------------------------

    print("\n" + "=" * 60)
    print("DRIFT EXPLANATION")
    print("=" * 60)
    print(explanation["explanation"])

    print("\nMost affected classes:")
    for class_name, score in explanation["most_affected_classes"]:
        print(f"  • {class_name}: {score:.3f}")

    print("\nDistribution changes:")
    for change in explanation["distribution_changes"]:
        print(
            f"  • {change['class']}: {change['direction']} by {change['change_pct']:.1f}%"
        )

    print(f"\nSeverity: {explanation['drift_severity']}")
    print(f"Confidence: {explanation['confidence']:.1%}")

    logger.info(f"\nExplanation complete! Results saved to {exp_dir}")

    return results


if __name__ == "__main__":
    run_explanation_experiment()