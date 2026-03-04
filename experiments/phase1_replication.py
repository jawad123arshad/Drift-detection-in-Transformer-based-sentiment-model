# # experiments/phase1_replication.py
# """
# Phase 1: Replicate DriftLens core experiments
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

# from data.data_loader import DataLoaderFactory
# from data.synthetic_drift_generator import DriftGenerator
# from models.feature_extractor import FeatureExtractor
# from detection.driftlens_adapter import DriftLensAdapter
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

# def run_phase1_experiment():
#     """Run Phase 1: Replication of DriftLens core results"""
    
#     logger.info("="*50)
#     logger.info("Starting Phase 1: DriftLens Replication")
#     logger.info("="*50)
    
#     # Load configuration
#     config = load_config()
    
#     # Create output directory for this experiment
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     exp_dir = Path(config['experiment']['output_dir']) / f'phase1_{timestamp}'
#     exp_dir.mkdir(parents=True, exist_ok=True)
    
#     # Save config for reproducibility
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
#     logger.info("Initializing DriftLens adapter...")
#     driftlens = DriftLensAdapter(config)
#     driftlens.estimate_baseline(
#         baseline_features, 
#         baseline_labels,
#         n_classes=len(class_names)
#     )
    
#     # Test on clean data (no drift expected)
#     logger.info("Testing on clean test data...")
#     test_features, test_labels = feature_extractor.extract_features(
#         test_loader, n_samples=2000
#     )
    
#     results_clean = driftlens.detect_drift_online(
#         test_features, test_labels
#     )
    
#     # Create synthetic drift scenarios
#     logger.info("Creating synthetic drift scenarios...")
    
#     # Sudden drift
#     logger.info("Generating sudden drift...")
#     sudden_loader = drift_generator.create_drift_stream(
#         test_loader.dataset,
#         drift_type='sudden',
#         change_point=500,
#         severity=0.7
#     )
#     sudden_features, sudden_labels = feature_extractor.extract_features(
#         sudden_loader
#     )
    
#     results_sudden = driftlens.detect_drift_online(
#         sudden_features, sudden_labels
#     )
    
#     # Incremental drift
#     logger.info("Generating incremental drift...")
#     incremental_loader = drift_generator.create_drift_stream(
#         test_loader.dataset,
#         drift_type='incremental',
#         start_point=500,
#         speed=0.02
#     )
#     incremental_features, incremental_labels = feature_extractor.extract_features(
#         incremental_loader
#     )
    
#     results_incremental = driftlens.detect_drift_online(
#         incremental_features, incremental_labels
#     )
    
#     # Periodic drift
#     logger.info("Generating periodic drift...")
#     periodic_loader = drift_generator.create_drift_stream(
#         test_loader.dataset,
#         drift_type='periodic',
#         period=200,
#         amplitude=0.5
#     )
#     periodic_features, periodic_labels = feature_extractor.extract_features(
#         periodic_loader
#     )
    
#     results_periodic = driftlens.detect_drift_online(
#         periodic_features, periodic_labels
#     )
    
#     # Generate visualizations
#     logger.info("Generating visualizations...")
    
#     # Plot clean results
#     if results_clean['drift_scores']:
#         fig = visualizer.plot_drift_scores(
#             timestamps=[s['timestamp'] for s in results_clean['drift_scores']],
#             scores=[s['global_score'] for s in results_clean['drift_scores']],
#             thresholds=[s['threshold'] for s in results_clean['drift_scores']],
#             drift_flags=[s['is_drift'] for s in results_clean['drift_scores']],
#             title="Drift Detection - Clean Test Data (No Drift Expected)"
#         )
#         fig.savefig(exp_dir / 'clean_drift.png')
#         plt.close(fig)
    
#     # Plot sudden drift
#     if results_sudden['drift_scores']:
#         fig = visualizer.plot_drift_scores(
#             timestamps=[s['timestamp'] for s in results_sudden['drift_scores']],
#             scores=[s['global_score'] for s in results_sudden['drift_scores']],
#             thresholds=[s['threshold'] for s in results_sudden['drift_scores']],
#             drift_flags=[s['is_drift'] for s in results_sudden['drift_scores']],
#             title="Drift Detection - Sudden Drift at Point 500"
#         )
#         fig.savefig(exp_dir / 'sudden_drift.png')
#         plt.close(fig)
    
#     # Plot incremental drift
#     if results_incremental['drift_scores']:
#         fig = visualizer.plot_drift_scores(
#             timestamps=[s['timestamp'] for s in results_incremental['drift_scores']],
#             scores=[s['global_score'] for s in results_incremental['drift_scores']],
#             thresholds=[s['threshold'] for s in results_incremental['drift_scores']],
#             drift_flags=[s['is_drift'] for s in results_incremental['drift_scores']],
#             title="Drift Detection - Incremental Drift"
#         )
#         fig.savefig(exp_dir / 'incremental_drift.png')
#         plt.close(fig)
    
#     # Plot periodic drift
#     if results_periodic['drift_scores']:
#         fig = visualizer.plot_drift_scores(
#             timestamps=[s['timestamp'] for s in results_periodic['drift_scores']],
#             scores=[s['global_score'] for s in results_periodic['drift_scores']],
#             thresholds=[s['threshold'] for s in results_periodic['drift_scores']],
#             drift_flags=[s['is_drift'] for s in results_periodic['drift_scores']],
#             title="Drift Detection - Periodic Drift"
#         )
#         fig.savefig(exp_dir / 'periodic_drift.png')
#         plt.close(fig)
    
#     # Save results summary
#     logger.info("Saving results summary...")
#     summary = {
#         'clean': driftlens.get_drift_summary(),
#         'sudden': {
#             'summary': driftlens.get_drift_summary(),
#             'drift_scores': results_sudden['drift_scores'][:10]  # First 10 windows
#         },
#         'incremental': {
#             'summary': driftlens.get_drift_summary(),
#             'drift_scores': results_incremental['drift_scores'][:10]
#         },
#         'periodic': {
#             'summary': driftlens.get_drift_summary(),
#             'drift_scores': results_periodic['drift_scores'][:10]
#         }
#     }
    
#     import json
#     with open(exp_dir / 'results_summary.json', 'w') as f:
#         json.dump(summary, f, indent=2, default=str)
    
#     logger.info(f"Phase 1 complete! Results saved to {exp_dir}")
    
#     # Print summary
#     print("\n" + "="*50)
#     print("PHASE 1 RESULTS SUMMARY")
#     print("="*50)
#     print(f"\nClean Data (No Drift Expected):")
#     print(f"  Mean drift score: {summary['clean']['mean_drift_score']:.4f}")
#     print(f"  Drift frequency: {summary['clean']['drift_frequency']:.2%}")
#     print(f"  Drift events: {summary['clean']['n_drift_events']}")
    
#     print(f"\nSudden Drift:")
#     print(f"  Mean drift score: {summary['sudden']['summary']['mean_drift_score']:.4f}")
#     print(f"  Drift frequency: {summary['sudden']['summary']['drift_frequency']:.2%}")
#     print(f"  Drift events: {summary['sudden']['summary']['n_drift_events']}")
    
#     print(f"\nIncremental Drift:")
#     print(f"  Mean drift score: {summary['incremental']['summary']['mean_drift_score']:.4f}")
#     print(f"  Drift frequency: {summary['incremental']['summary']['drift_frequency']:.2%}")
#     print(f"  Drift events: {summary['incremental']['summary']['n_drift_events']}")
    
#     print(f"\nPeriodic Drift:")
#     print(f"  Mean drift score: {summary['periodic']['summary']['mean_drift_score']:.4f}")
#     print(f"  Drift frequency: {summary['periodic']['summary']['drift_frequency']:.2%}")
#     print(f"  Drift events: {summary['periodic']['summary']['n_drift_events']}")
    
#     return summary

# if __name__ == "__main__":
#     # Import plt here to avoid circular imports
#     import matplotlib.pyplot as plt
#     run_phase1_experiment()



"""
Phase 1: Optimized DriftLens Replication Experiment
"""

import yaml
import numpy as np
import torch
from pathlib import Path
import logging
from datetime import datetime
import json
import matplotlib.pyplot as plt

from data.data_loader import DataLoaderFactory
from data.synthetic_drift_generator import DriftGenerator
from models.feature_extractor import FeatureExtractor
from detection.driftlens_adapter import DriftLensAdapter
from visualization.plots import DriftVisualizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================
# CONFIG LOADER
# ============================================================

def load_config():
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ============================================================
# SCENARIO RUNNER
# ============================================================

def run_scenario(
    name,
    loader,
    feature_extractor,
    driftlens,
    visualizer,
    exp_dir,
    title
):
    """
    Runs feature extraction + drift detection + plotting
    for a given scenario.
    """

    logger.info(f"Running scenario: {name}")

    features, labels = feature_extractor.extract_features(loader)

    results = driftlens.detect_drift_online(features, labels)

    summary = driftlens.get_drift_summary()

    # Plot
    if results["drift_scores"]:
        fig = visualizer.plot_drift_scores(
            timestamps=[s["timestamp"] for s in results["drift_scores"]],
            scores=[s["global_score"] for s in results["drift_scores"]],
            thresholds=[s["threshold"] for s in results["drift_scores"]],
            drift_flags=[s["is_drift"] for s in results["drift_scores"]],
            title=title,
        )
        fig.savefig(exp_dir / f"{name}_drift.png")
        plt.close(fig)

    return {
        "summary": summary,
        "drift_scores": results["drift_scores"][:10],
    }


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def run_phase1_experiment():

    logger.info("=" * 60)
    logger.info("PHASE 1: DriftLens Replication (Optimized)")
    logger.info("=" * 60)

    config = load_config()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = Path(config["experiment"]["output_dir"]) / f"phase1_{timestamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    with open(exp_dir / "config.yaml", "w") as f:
        yaml.dump(config, f)

    # Initialize modules
    data_factory = DataLoaderFactory(config)
    feature_extractor = FeatureExtractor(config)
    drift_generator = DriftGenerator(config)
    visualizer = DriftVisualizer(config)

    # Load data
    train_loader,val_loader ,test_loader, class_names = data_factory.get_data_loaders()

    # Baseline extraction
    baseline_features, baseline_labels = feature_extractor.extract_features(
        train_loader, n_samples=5000
    )

    driftlens = DriftLensAdapter(config)
    driftlens.estimate_baseline(
        baseline_features,
        baseline_labels,
        n_classes=len(class_names),
    )

    results_summary = {}

    # ========================================================
    # CLEAN DATA
    # ========================================================

    results_summary["clean"] = run_scenario(
        name="clean",
        loader=test_loader,
        feature_extractor=feature_extractor,
        driftlens=driftlens,
        visualizer=visualizer,
        exp_dir=exp_dir,
        title="Drift Detection - Clean Test Data",
    )

    # ========================================================
    # DRIFT SCENARIOS
    # ========================================================

    scenarios = {
        "sudden": {
            "drift_type": "sudden",
            "params": {"change_point": 500, "severity": 0.7},
            "title": "Sudden Drift at Point 500",
        },
        "incremental": {
            "drift_type": "incremental",
            "params": {"start_point": 500, "speed": 0.02},
            "title": "Incremental Drift",
        },
        "periodic": {
            "drift_type": "periodic",
            "params": {"period": 200, "amplitude": 0.5},
            "title": "Periodic Drift",
        },
    }

    for name, cfg in scenarios.items():

        drift_loader = drift_generator.create_drift_stream(
            test_loader.dataset,
            drift_type=cfg["drift_type"],
            **cfg["params"],
        )

        results_summary[name] = run_scenario(
            name=name,
            loader=drift_loader,
            feature_extractor=feature_extractor,
            driftlens=driftlens,
            visualizer=visualizer,
            exp_dir=exp_dir,
            title=f"Drift Detection - {cfg['title']}",
        )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    with open(exp_dir / "results_summary.json", "w") as f:
        json.dump(results_summary, f, indent=2, default=str)

    logger.info(f"Experiment completed. Results saved to {exp_dir}")

    # Print quick summary
    print("\n" + "=" * 60)
    print("PHASE 1 RESULTS SUMMARY")
    print("=" * 60)

    for name, result in results_summary.items():
        s = result["summary"]
        print(f"\n{name.upper()}:")
        print(f"  Mean drift score: {s['mean_drift_score']:.4f}")
        print(f"  Drift frequency: {s['drift_frequency']:.2%}")
        print(f"  Drift events: {s['n_drift_events']}")

    return results_summary


if __name__ == "__main__":
    run_phase1_experiment()