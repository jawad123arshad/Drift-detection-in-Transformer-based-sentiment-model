# main.py
"""
Main entry point for the DriftLens Research Project
Run all three phases of the experiment
"""

import argparse
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def main():
    parser = argparse.ArgumentParser(description='DriftLens Research Project')
    # FIXED: Changed type to str to accept 'all' as a string
    parser.add_argument('--phase', type=str, choices=['1', '2', '3', 'all'], 
                       default='all', help='Which phase to run (1, 2, 3, or all)')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to config file')
    
    args = parser.parse_args()
    
    print("="*60)
    print("DriftLens Research Project - RA Application Portfolio")
    print("="*60)
    
    # Convert string phase to appropriate value
    phase = args.phase
    
    if phase == '1' or phase == 'all':
        print("\n🔬 Running Phase 1: DriftLens Replication")
        print("-"*40)
        from experiments.phase1_replication import run_phase1_experiment
        run_phase1_experiment()
    
    if phase == '2' or phase == 'all':
        print("\n🔬 Running Phase 2: Drift Pattern Analysis")
        print("-"*40)
        from experiments.phase2_pattern_analysis import run_pattern_analysis_experiment
        run_pattern_analysis_experiment()
    
    if phase == '3' or phase == 'all':
        print("\n🔬 Running Phase 3: Explainable Drift Detection")
        print("-"*40)
        from experiments.phase3_explanations import run_explanation_experiment
        run_explanation_experiment()
    
    print("\n" + "="*60)
    print("✅ All experiments complete! Check the 'results' folder for outputs.")
    print("="*60)

if __name__ == "__main__":
    main()



# """
# Main entry point for DriftLens Research Project.

# Responsibilities:
# - CLI experiment orchestration
# - Phase execution control
# - Error-safe experiment running
# - Lazy module loading (performance optimization)
# """

# import argparse
# import sys
# import os
# import logging
# from typing import Callable

# # Add project root to path
# sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# # ==========================================================
# # Logging Setup
# # ==========================================================

# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
# )

# logger = logging.getLogger("DriftLens-Main")


# # ==========================================================
# # Phase Execution Helpers
# # ==========================================================

# def safe_execute_phase(phase_name: str, runner: Callable):
#     """
#     Execute experiment phase safely with error isolation.
#     Prevents one failed phase from breaking entire pipeline.
#     """

#     try:
#         logger.info(f"Running Phase {phase_name}")
#         logger.info("-" * 50)

#         runner()

#         logger.info(f"Phase {phase_name} completed successfully")

#     except Exception as e:
#         logger.exception(f"Phase {phase_name} failed")
#         logger.error(str(e))


# # ==========================================================
# # Main
# # ==========================================================

# def main():

#     parser = argparse.ArgumentParser(
#         description="DriftLens Research Experiment Runner"
#     )

#     parser.add_argument(
#         "--phase",
#         type=str,
#         choices=["1", "2", "3", "all"],
#         default="all",
#         help="Which experiment phase to run"
#     )

#     parser.add_argument(
#         "--config",
#         type=str,
#         default="config.yaml",
#         help="Path to configuration file"
#     )

#     args = parser.parse_args()

#     print("=" * 60)
#     print("DriftLens Research Project - RA Application Portfolio")
#     print("=" * 60)

#     phase = args.phase

#     # ======================================================
#     # Lazy Import Experiments (Performance Optimization)
#     # ======================================================

#     if phase in ["1", "all"]:
#         safe_execute_phase(
#             "1: DriftLens Replication",
#             lambda: __import__(
#                 "experiments.phase1_replication",
#                 fromlist=["run_phase1_experiment"]
#             ).run_phase1_experiment()
#         )

#     if phase in ["2", "all"]:
#         safe_execute_phase(
#             "2: Drift Pattern Analysis",
#             lambda: __import__(
#                 "experiments.phase2_pattern_analysis",
#                 fromlist=["run_pattern_analysis_experiment"]
#             ).run_pattern_analysis_experiment()
#         )

#     if phase in ["3", "all"]:
#         safe_execute_phase(
#             "3: Explainable Drift Detection",
#             lambda: __import__(
#                 "experiments.phase3_explanations",
#                 fromlist=["run_explanation_experiment"]
#             ).run_explanation_experiment()
#         )

#     print("\n" + "=" * 60)
#     print("✅ Experiments Completed")
#     print("Check results directory for outputs")
#     print("=" * 60)


# if __name__ == "__main__":
#     main()