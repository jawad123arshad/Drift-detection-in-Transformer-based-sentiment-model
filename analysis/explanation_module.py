# analysis/explanation_module.py
"""
Explainable AI module for drift characterization.
Provides human-readable explanations for detected drift.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from collections import Counter

logger = logging.getLogger(__name__)

class DriftExplainer:
    """
    Generate human-readable explanations for detected drift.
    """
    
    def __init__(self, config: dict, class_names: Dict[int, str]):
        self.config = config
        self.class_names = class_names
        self.n_classes = len(class_names)
        
    def explain_drift(self,
                     drift_scores: List[Dict],
                     per_label_distances: Dict[int, List[float]],
                     baseline_labels: np.ndarray,
                     window_labels: np.ndarray,
                     top_k: int = 3) -> Dict:
        """
        Generate comprehensive drift explanation.
        
        Returns:
            Dictionary with natural language explanation and supporting evidence
        """
        # Get latest drift score
        latest = drift_scores[-1] if drift_scores else None
        if not latest:
            return {'explanation': 'No drift data available'}
        
        # Identify most affected classes
        if per_label_distances:
            # Get average distance for each class
            avg_distances = {
                label: np.mean(distances) 
                for label, distances in per_label_distances.items()
                if distances
            }
            
            # Sort by distance
            sorted_classes = sorted(avg_distances.items(), 
                                   key=lambda x: x[1], 
                                   reverse=True)
            
            most_affected = [
                (self.class_names[label], score) 
                for label, score in sorted_classes[:top_k]
            ]
        else:
            most_affected = []
        
        # Analyze class distribution changes
        baseline_dist = Counter(baseline_labels)
        window_dist = Counter(window_labels)
        
        distribution_changes = []
        for label in range(self.n_classes):
            baseline_pct = baseline_dist.get(label, 0) / len(baseline_labels)
            window_pct = window_dist.get(label, 0) / len(window_labels)
            change = window_pct - baseline_pct
            
            if abs(change) > 0.05:  # 5% threshold
                direction = "increased" if change > 0 else "decreased"
                distribution_changes.append({
                    'class': self.class_names[label],
                    'direction': direction,
                    'change_pct': abs(change) * 100
                })
        
        # Generate natural language explanation
        explanation = self._generate_text_explanation(
            latest, most_affected, distribution_changes
        )
        
        return {
            'explanation': explanation,
            'most_affected_classes': most_affected,
            'distribution_changes': distribution_changes[:top_k],
            'drift_severity': self._categorize_severity(latest['global_score']),
            'confidence': min(latest['global_score'] / latest['threshold'], 1.0)
        }
    
    def _generate_text_explanation(self,
                                  latest: Dict,
                                  most_affected: List[Tuple[str, float]],
                                  distribution_changes: List[Dict]) -> str:
        """Generate natural language explanation - FIXED without emojis"""
        
        # Severity description
        severity = self._categorize_severity(latest['global_score'])
        
        # Drift status - removed emojis to avoid font issues
        if latest['is_drift']:
            status = f"DRIFT DETECTED (Score: {latest['global_score']:.3f} > Threshold: {latest['threshold']:.3f})"
        else:
            status = f"No drift detected (Score: {latest['global_score']:.3f} < Threshold: {latest['threshold']:.3f})"
        
        # Most affected classes
        if most_affected:
            affected_text = "\n\nMost affected classes:\n"
            for class_name, score in most_affected:
                affected_text += f"  • {class_name}: drift distance = {score:.3f}\n"
        else:
            affected_text = ""
        
        # Distribution changes
        if distribution_changes:
            dist_text = "\n\nNotable distribution changes:\n"
            for change in distribution_changes:
                dist_text += f"  • {change['class']} {change['direction']} by {change['change_pct']:.1f}%\n"
        else:
            dist_text = ""
        
        # Severity description
        severity_text = f"\n\nDrift severity: {severity}"
        
        return status + affected_text + dist_text + severity_text
    
    def _categorize_severity(self, score: float) -> str:
        """Categorize drift severity"""
        if score < 0.2:
            return "Low (minimal distribution shift)"
        elif score < 0.4:
            return "Moderate (noticeable changes)"
        elif score < 0.6:
            return "High (significant shift)"
        else:
            return "Critical (severe distribution change)"
    
    def get_visual_explanation(self,
                              drift_scores: List[Dict],
                              per_label_distances: Dict[int, List[float]]) -> Dict:
        """
        Prepare data for visual explanation dashboard
        """
        timestamps = [s['timestamp'] for s in drift_scores]
        global_scores = [s['global_score'] for s in drift_scores]
        thresholds = [s['threshold'] for s in drift_scores]
        drift_flags = [s['is_drift'] for s in drift_scores]
        
        # Prepare per-label data for visualization
        label_names = [self.class_names[i] for i in range(self.n_classes)]
        label_time_series = []
        
        for label in range(self.n_classes):
            if label in per_label_distances:
                # Pad if necessary
                distances = per_label_distances[label]
                if len(distances) < len(timestamps):
                    distances = distances + [0] * (len(timestamps) - len(distances))
                label_time_series.append({
                    'name': self.class_names[label],
                    'data': distances[:len(timestamps)]
                })
        
        return {
            'timestamps': timestamps,
            'global_scores': global_scores,
            'thresholds': thresholds,
            'drift_flags': drift_flags,
            'label_time_series': label_time_series,
            'label_names': label_names
        }


# analysis/explanation_module_optimized.py

# import numpy as np
# from typing import Dict, List
# from scipy.stats import chi2_contingency
# import logging

# logger = logging.getLogger(__name__)


# class DriftExplainer:

#     def __init__(self, config: dict, class_names: Dict[int, str]):
#         """
#         config example:
#         {
#             "distribution_alpha": 0.05,
#             "top_k": 3
#         }
#         """
#         self.config = config
#         self.class_names = class_names
#         self.n_classes = len(class_names)
#         self.alpha = config.get("distribution_alpha", 0.05)
#         self.top_k = config.get("top_k", 3)

#     # ============================================================
#     # MAIN EXPLANATION FUNCTION
#     # ============================================================

#     def explain_drift(
#         self,
#         drift_scores: List[Dict],
#         per_label_distances: Dict[int, List[float]],
#         baseline_labels: np.ndarray,
#         window_labels: np.ndarray,
#     ) -> Dict:

#         if not drift_scores:
#             return {"explanation": "No drift data available"}

#         latest = drift_scores[-1]

#         # --------------------------------------------------------
#         # Most affected classes (robust median instead of mean)
#         # --------------------------------------------------------
#         most_affected = self._get_most_affected(per_label_distances)

#         # --------------------------------------------------------
#         # Distribution change analysis (Chi-square test)
#         # --------------------------------------------------------
#         distribution_changes = self._analyze_distribution_shift(
#             baseline_labels, window_labels
#         )

#         explanation = self._generate_text_explanation(
#             latest, most_affected, distribution_changes
#         )

#         return {
#             "explanation": explanation,
#             "most_affected_classes": most_affected,
#             "distribution_changes": distribution_changes,
#             "drift_severity": self._categorize_severity(latest["global_score"]),
#             "confidence": min(latest["global_score"] / latest["threshold"], 1.0),
#         }

#     # ============================================================
#     # MOST AFFECTED CLASSES
#     # ============================================================

#     def _get_most_affected(self, per_label_distances):

#         if not per_label_distances:
#             return []

#         # Use median instead of mean (robust to spikes)
#         scores = {
#             label: np.median(distances)
#             for label, distances in per_label_distances.items()
#             if len(distances) > 0
#         }

#         if not scores:
#             return []

#         sorted_classes = sorted(
#             scores.items(),
#             key=lambda x: x[1],
#             reverse=True
#         )[:self.top_k]

#         return [
#             (self.class_names[label], float(score))
#             for label, score in sorted_classes
#         ]

#     # ============================================================
#     # DISTRIBUTION SHIFT (STATISTICALLY SOUND)
#     # ============================================================

#     def _analyze_distribution_shift(
#         self,
#         baseline_labels: np.ndarray,
#         window_labels: np.ndarray,
#     ) -> List[Dict]:

#         if len(baseline_labels) == 0 or len(window_labels) == 0:
#             return []

#         # Vectorized bincount (fast)
#         baseline_counts = np.bincount(
#             baseline_labels,
#             minlength=self.n_classes
#         )

#         window_counts = np.bincount(
#             window_labels,
#             minlength=self.n_classes
#         )

#         # Chi-square test for distribution change
#         contingency = np.vstack([baseline_counts, window_counts])
#         chi2, p_value, _, _ = chi2_contingency(contingency)

#         if p_value > self.alpha:
#             return []  # No statistically significant change

#         # Compute percentage change per class
#         baseline_pct = baseline_counts / baseline_counts.sum()
#         window_pct = window_counts / window_counts.sum()

#         changes = window_pct - baseline_pct

#         results = []

#         for label in range(self.n_classes):
#             if abs(changes[label]) > 0.01:  # 1% threshold for sensitivity
#                 results.append({
#                     "class": self.class_names[label],
#                     "direction": "increased" if changes[label] > 0 else "decreased",
#                     "change_pct": float(abs(changes[label]) * 100)
#                 })

#         # Sort by magnitude
#         results.sort(key=lambda x: x["change_pct"], reverse=True)

#         return results[:self.top_k]

#     # ============================================================
#     # TEXT GENERATION
#     # ============================================================

#     def _generate_text_explanation(
#         self,
#         latest: Dict,
#         most_affected,
#         distribution_changes,
#     ) -> str:

#         severity = self._categorize_severity(latest["global_score"])

#         if latest["is_drift"]:
#             status = (
#                 f"DRIFT DETECTED "
#                 f"(Score {latest['global_score']:.3f} "
#                 f"> Threshold {latest['threshold']:.3f})"
#             )
#         else:
#             status = (
#                 f"No drift detected "
#                 f"(Score {latest['global_score']:.3f} "
#                 f"< Threshold {latest['threshold']:.3f})"
#             )

#         explanation = status

#         if most_affected:
#             explanation += "\n\nMost affected classes:"
#             for cls, score in most_affected:
#                 explanation += f"\n - {cls}: distance {score:.3f}"

#         if distribution_changes:
#             explanation += "\n\nSignificant distribution shifts:"
#             for change in distribution_changes:
#                 explanation += (
#                     f"\n - {change['class']} "
#                     f"{change['direction']} "
#                     f"by {change['change_pct']:.2f}%"
#                 )

#         explanation += f"\n\nDrift severity: {severity}"

#         return explanation

#     # ============================================================
#     # SEVERITY
#     # ============================================================

#     def _categorize_severity(self, score: float) -> str:

#         if score < 0.15:
#             return "Low"
#         elif score < 0.35:
#             return "Moderate"
#         elif score < 0.6:
#             return "High"
#         else:
#             return "Critical"


# import numpy as np
# from typing import Dict, List, Tuple
# from scipy.stats import chi2_contingency
# import logging

# logger = logging.getLogger(__name__)


# class DriftExplainer:
#     """
#     Explainable Drift Analysis Module
#     Production safe + research ready.
#     """

#     def __init__(self, config: dict, class_names: Dict[int, str]):

#         self.config = config
#         self.class_names = class_names
#         self.n_classes = len(class_names)

#         self.alpha = float(config.get("distribution_alpha", 0.05))
#         self.top_k = int(config.get("top_k", 3))

#         self.severity_thresholds = {
#             "low": 0.15,
#             "moderate": 0.35,
#             "high": 0.60
#         }

#         logger.info(f"DriftExplainer initialized | Classes={self.n_classes}")

#     # ============================================================
#     # PUBLIC API
#     # ============================================================

#     def explain_drift(
#         self,
#         drift_scores: List[Dict],
#         per_label_distances: Dict[int, List[float]],
#         baseline_labels: np.ndarray,
#         window_labels: np.ndarray,
#     ) -> Dict:

#         if not drift_scores:
#             return {"explanation": "No drift data available"}

#         latest = drift_scores[-1]

#         # Most affected classes
#         most_affected = self._get_most_affected_classes(per_label_distances)

#         # Distribution shift analysis
#         distribution_changes = self._analyze_distribution_shift(
#             baseline_labels,
#             window_labels
#         )

#         explanation_text = self._generate_text_explanation(
#             latest,
#             most_affected,
#             distribution_changes
#         )

#         score = float(latest.get("global_score", 0))
#         threshold = float(max(latest.get("threshold", 1e-6), 1e-6))

#         return {
#             "explanation": explanation_text,
#             "most_affected_classes": most_affected,
#             "distribution_changes": distribution_changes,
#             "drift_severity": self._categorize_severity(score),
#             "confidence": min(score / threshold, 1.0)
#         }

#     # ============================================================
#     # MOST AFFECTED CLASS ANALYSIS
#     # ============================================================

#     def _get_most_affected_classes(
#         self,
#         per_label_distances: Dict[int, List[float]]
#     ) -> List[Tuple[str, float]]:

#         if not per_label_distances:
#             return []

#         scores = {}

#         for label, distances in per_label_distances.items():
#             if len(distances) > 0:
#                 scores[label] = float(np.median(distances))

#         if not scores:
#             return []

#         sorted_scores = sorted(
#             scores.items(),
#             key=lambda x: x[1],
#             reverse=True
#         )[:self.top_k]

#         return [
#             (self.class_names.get(label, f"class_{label}"), score)
#             for label, score in sorted_scores
#         ]

#     # ============================================================
#     # DISTRIBUTION SHIFT ANALYSIS
#     # ============================================================

#     def _analyze_distribution_shift(
#         self,
#         baseline_labels: np.ndarray,
#         window_labels: np.ndarray
#     ) -> List[Dict]:

#         if len(baseline_labels) == 0 or len(window_labels) == 0:
#             return []

#         baseline_counts = np.bincount(
#             baseline_labels,
#             minlength=self.n_classes
#         )

#         window_counts = np.bincount(
#             window_labels,
#             minlength=self.n_classes
#         )

#         try:
#             contingency = np.vstack([baseline_counts, window_counts])
#             _, p_value, _, _ = chi2_contingency(contingency)

#             if p_value > self.alpha:
#                 return []

#         except Exception as e:
#             logger.warning(f"Chi-square test failed: {e}")
#             return []

#         baseline_pct = baseline_counts / max(baseline_counts.sum(), 1)
#         window_pct = window_counts / max(window_counts.sum(), 1)

#         changes = window_pct - baseline_pct

#         results = []

#         for label in range(self.n_classes):
#             if abs(changes[label]) > 0.01:
#                 results.append({
#                     "class": self.class_names.get(label, f"class_{label}"),
#                     "direction": "increased" if changes[label] > 0 else "decreased",
#                     "change_pct": float(abs(changes[label]) * 100)
#                 })

#         results.sort(key=lambda x: x["change_pct"], reverse=True)

#         return results[:self.top_k]

#     # ============================================================
#     # TEXT EXPLANATION ENGINE
#     # ============================================================

#     def _generate_text_explanation(
#         self,
#         latest: Dict,
#         most_affected: List[Tuple[str, float]],
#         distribution_changes: List[Dict],
#     ) -> str:

#         score = float(latest.get("global_score", 0))
#         threshold = float(max(latest.get("threshold", 1e-6), 1e-6))

#         if latest.get("is_drift", False):
#             status = (
#                 f"DRIFT DETECTED "
#                 f"(Score={score:.3f} > Threshold={threshold:.3f})"
#             )
#         else:
#             status = (
#                 f"No drift detected "
#                 f"(Score={score:.3f} < Threshold={threshold:.3f})"
#             )

#         explanation = [status]

#         if most_affected:
#             explanation.append("\nMost affected classes:")
#             for cls, dist in most_affected:
#                 explanation.append(f" - {cls}: distance={dist:.4f}")

#         if distribution_changes:
#             explanation.append("\nSignificant distribution shifts:")
#             for change in distribution_changes:
#                 explanation.append(
#                     f" - {change['class']} "
#                     f"{change['direction']} "
#                     f"by {change['change_pct']:.2f}%"
#                 )

#         explanation.append(
#             f"\nDrift severity: {self._categorize_severity(score)}"
#         )

#         return "\n".join(explanation)

#     # ============================================================
#     # SEVERITY CLASSIFICATION
#     # ============================================================

#     def _categorize_severity(self, score: float) -> str:

#         if score < self.severity_thresholds["low"]:
#             return "Low"
#         elif score < self.severity_thresholds["moderate"]:
#             return "Moderate"
#         elif score < self.severity_thresholds["high"]:
#             return "High"
#         else:
#             return "Critical"