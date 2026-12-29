# # detection/driftlens_adapter.py
# """
# Adapter for drift detection with fallback implementation.
# Uses custom implementation if real DriftLens is not available.
# """

# import numpy as np
# from typing import Dict, List, Tuple, Optional
# import logging
# from scipy.spatial.distance import cosine, euclidean

# # Try to import real DriftLens, but continue if not available
# try:
#     from driftlens import DriftLens
#     DRIFTLENS_AVAILABLE = True
# except ImportError:
#     DRIFTLENS_AVAILABLE = False
#     # Define a dummy class
#     class DriftLens:
#         pass

# logger = logging.getLogger(__name__)

# class DriftLensAdapter:
#     """
#     Wrapper for drift detection with fallback implementation.
#     Uses real DriftLens if available, otherwise uses custom implementation.
#     """
    
#     def __init__(self, config: dict):
#         self.config = config
#         self.window_size = config['driftlens']['window_size']
#         self.stride = config['driftlens']['stride']
#         self.threshold_percentile = config['driftlens']['threshold_percentile']
        
#         # Initialize DriftLens if available
#         self.driftlens = DriftLens() if DRIFTLENS_AVAILABLE else None
        
#         # Storage for results
#         self.baseline_features = None
#         self.baseline_labels = None
#         self.n_classes = None
#         self.drift_scores = []
#         self.per_label_scores = []
#         self.timestamps = []
        
#         logger.info(f"DriftLens adapter initialized (using {'real' if DRIFTLENS_AVAILABLE else 'custom'} implementation)")
        
#     def estimate_baseline(self, 
#                          features: np.ndarray, 
#                          labels: np.ndarray,
#                          n_classes: int = 10):
#         """
#         Estimate baseline distribution.
#         This is the offline phase.
#         """
#         logger.info("Estimating baseline distribution...")
        
#         self.baseline_features = features
#         self.baseline_labels = labels
#         self.n_classes = n_classes
        
#         # If real DriftLens is available, use it
#         if DRIFTLENS_AVAILABLE and self.driftlens is not None:
#             try:
#                 self.driftlens.estimate_baseline(
#                     X_ref=features,
#                     y_ref=labels,
#                     n_classes=n_classes
#                 )
#                 logger.info("Baseline estimation complete (using real DriftLens)")
#                 return
#             except Exception as e:
#                 logger.warning(f"Real DriftLens estimation failed: {e}. Using custom implementation.")
        
#         # Custom baseline estimation (just store the data)
#         logger.info("Baseline estimation complete (using custom implementation)")
        
#     def detect_drift_online(self, 
#                            new_features: np.ndarray,
#                            new_labels: np.ndarray,
#                            timestamps: Optional[List] = None) -> Dict:
#         """
#         Detect drift in new data stream.
#         This is the online phase.
        
#         Returns:
#             Dictionary with drift scores and per-label analysis
#         """
#         if timestamps is None:
#             timestamps = list(range(len(new_features)))
        
#         # Try using real DriftLens if available
#         if DRIFTLENS_AVAILABLE and self.driftlens is not None:
#             try:
#                 return self._detect_with_realdriftlens(new_features, new_labels, timestamps)
#             except Exception as e:
#                 logger.warning(f"Real DriftLens detection failed: {e}. Using custom implementation.")
        
#         # Use custom implementation
#         return self._detect_with_custom(new_features, new_labels, timestamps)
    
#     def _detect_with_realdriftlens(self, new_features, new_labels, timestamps):
#         """Use real DriftLens for detection"""
#         # Initialize results storage
#         all_scores = []
#         per_label_distances = {i: [] for i in range(self.n_classes)}
        
#         # Process in windows
#         for i in range(0, len(new_features) - self.window_size + 1, self.stride):
#             window_features = new_features[i:i + self.window_size]
#             window_labels = new_labels[i:i + self.window_size]
#             window_time = timestamps[i + self.window_size // 2]
            
#             # Use DriftLens to compute drift
#             drift_result = self.driftlens.compute_drift_window(
#                 X_window=window_features,
#                 y_window=window_labels
#             )
            
#             all_scores.append({
#                 'timestamp': window_time,
#                 'global_score': drift_result['global_drift_score'],
#                 'is_drift': drift_result['global_drift_score'] > drift_result['threshold'],
#                 'threshold': drift_result['threshold'],
#                 'per_label': drift_result['per_label_drift_scores']
#             })
            
#             # Store per-label scores
#             for label, score in drift_result['per_label_drift_scores'].items():
#                 per_label_distances[label].append(score)
        
#         self.drift_scores = all_scores
#         self.per_label_scores = per_label_distances
        
#         return {
#             'drift_scores': all_scores,
#             'per_label_distances': per_label_distances
#         }
    
#     def _detect_with_custom(self, new_features, new_labels, timestamps):
#         """Custom drift detection implementation"""
#         logger.info("Using custom drift detection implementation")
        
#         # Initialize results storage
#         all_scores = []
#         per_label_distances = {i: [] for i in range(self.n_classes)}
        
#         # Process in windows
#         for i in range(0, len(new_features) - self.window_size + 1, self.stride):
#             window_features = new_features[i:i + self.window_size]
#             window_labels = new_labels[i:i + self.window_size]
#             window_time = timestamps[i + self.window_size // 2]
            
#             # Calculate drift for this window
#             global_score, per_label, threshold = self._custom_drift_calculation(
#                 window_features, window_labels
#             )
            
#             all_scores.append({
#                 'timestamp': window_time,
#                 'global_score': float(global_score),
#                 'is_drift': bool(global_score > threshold),
#                 'threshold': float(threshold),
#                 'per_label': {int(k): float(v) for k, v in per_label.items()}
#             })
            
#             # Store per-label scores separately
#             for label, score in per_label.items():
#                 if label not in per_label_distances:
#                     per_label_distances[label] = []
#                 per_label_distances[label].append(float(score))
        
#         # Store results
#         self.drift_scores = all_scores
#         self.per_label_scores = per_label_distances
        
#         return {
#             'drift_scores': all_scores,
#             'per_label_distances': per_label_distances
#         }
    
#     def _custom_drift_calculation(self, 
#                                   window_features: np.ndarray,
#                                   window_labels: np.ndarray) -> Tuple[float, Dict, float]:
#         """
#         Custom drift calculation using statistical distances.
#         Used as fallback if DriftLens is not available.
#         """
#         if self.baseline_features is None or self.baseline_labels is None:
#             raise ValueError("Baseline must be estimated first")
        
#         per_label_scores = {}
        
#         # Calculate per-label centroids for baseline
#         baseline_centroids = {}
#         for label in range(self.n_classes):
#             mask = self.baseline_labels == label
#             if np.any(mask):
#                 baseline_centroids[label] = np.mean(self.baseline_features[mask], axis=0)
        
#         # Calculate per-label centroids for window
#         window_centroids = {}
#         for label in range(self.n_classes):
#             mask = window_labels == label
#             if np.any(mask):
#                 window_centroids[label] = np.mean(window_features[mask], axis=0)
        
#         # Calculate distances for each label
#         distances = []
#         for label in range(self.n_classes):
#             if label in baseline_centroids and label in window_centroids:
#                 # Use cosine distance for high-dimensional features
#                 try:
#                     dist = cosine(baseline_centroids[label], window_centroids[label])
#                 except:
#                     # Fallback to euclidean if cosine fails
#                     dist = euclidean(baseline_centroids[label], window_centroids[label])
#                 per_label_scores[label] = dist
#                 distances.append(dist)
#             else:
#                 per_label_scores[label] = 0.0
        
#         # Global score is mean of per-label distances
#         global_score = np.mean(distances) if distances else 0.0
        
#         # Calculate threshold as percentile of baseline self-distances
#         # Sample random windows from baseline to estimate threshold
#         baseline_distances = []
#         n_samples = min(100, len(self.baseline_features) - self.window_size)
        
#         for _ in range(n_samples):
#             # Random sampling from baseline
#             start_idx = np.random.randint(0, len(self.baseline_features) - self.window_size)
#             sample_features = self.baseline_features[start_idx:start_idx + self.window_size]
#             sample_labels = self.baseline_labels[start_idx:start_idx + self.window_size]
            
#             # Calculate centroids for this sample
#             sample_centroids = {}
#             for label in range(self.n_classes):
#                 mask = sample_labels == label
#                 if np.any(mask):
#                     sample_centroids[label] = np.mean(sample_features[mask], axis=0)
            
#             # Calculate distance from baseline
#             sample_distances = []
#             for label in range(self.n_classes):
#                 if label in baseline_centroids and label in sample_centroids:
#                     try:
#                         dist = cosine(baseline_centroids[label], sample_centroids[label])
#                     except:
#                         dist = euclidean(baseline_centroids[label], sample_centroids[label])
#                     sample_distances.append(dist)
            
#             if sample_distances:
#                 baseline_distances.append(np.mean(sample_distances))
        
#         if baseline_distances:
#             threshold = np.percentile(baseline_distances, self.threshold_percentile)
#         else:
#             threshold = 0.5  # Default threshold
        
#         return global_score, per_label_scores, threshold
    
#     def get_drift_summary(self) -> Dict:
#         """Get summary statistics of drift detection"""
#         if not self.drift_scores:
#             return {}
        
#         scores = [s['global_score'] for s in self.drift_scores]
#         drift_flags = [s['is_drift'] for s in self.drift_scores]
        
#         return {
#             'mean_drift_score': float(np.mean(scores)),
#             'max_drift_score': float(np.max(scores)),
#             'min_drift_score': float(np.min(scores)),
#             'drift_frequency': float(np.mean(drift_flags)),
#             'n_drift_events': int(sum(drift_flags)),
#             'total_windows': int(len(self.drift_scores))
#         }

# """
# Optimized DriftLens Adapter (Statistically Calibrated Version)

# Key Improvements:
# - Sliding-window threshold estimation (no random sampling)
# - Stable threshold = mean + 3 * std
# - Weighted global drift score
# - Fully vectorized centroid calculations
# - Deterministic and reproducible
# """

# import numpy as np
# from typing import Dict, List, Optional
# import logging
# from scipy.spatial.distance import cdist

# logger = logging.getLogger(__name__)


# class DriftLensAdapter:

#     # =========================================================
#     # INIT
#     # =========================================================

#     def __init__(self, config: dict):
#         self.config = config
#         self.window_size = config['driftlens']['window_size']
#         self.stride = config['driftlens']['stride']

#         # Baseline statistics
#         self.baseline_centroids = None
#         self.threshold = None
#         self.n_classes = None

#         # Results
#         self.drift_scores = []
#         self.per_label_scores = []

#         logger.info("DriftLens adapter initialized (clean calibrated version)")

#     # =========================================================
#     # OFFLINE PHASE
#     # =========================================================

#     def estimate_baseline(
#         self,
#         features: np.ndarray,
#         labels: np.ndarray,
#         n_classes: int = 10
#     ):
#         """
#         Estimate baseline centroids and compute drift threshold
#         using sliding-window self-comparison.
#         """

#         logger.info("Estimating baseline...")

#         self.n_classes = n_classes

#         # Compute baseline centroids using full reference data
#         self.baseline_centroids = self._compute_centroids(features, labels)

#         # Compute threshold using sliding windows
#         self.threshold = self._compute_threshold(features, labels)

#         logger.info(f"Baseline ready. Threshold = {self.threshold:.4f}")

#     # =========================================================
#     # ONLINE PHASE
#     # =========================================================

#     def detect_drift_online(
#         self,
#         new_features: np.ndarray,
#         new_labels: np.ndarray,
#         timestamps: Optional[List] = None
#     ) -> Dict:

#         if self.baseline_centroids is None:
#             raise ValueError("Baseline must be estimated first.")

#         if timestamps is None:
#             timestamps = np.arange(len(new_features))

#         all_scores = []
#         per_label_distances = {i: [] for i in range(self.n_classes)}

#         for i in range(0, len(new_features) - self.window_size + 1, self.stride):

#             window_X = new_features[i:i + self.window_size]
#             window_y = new_labels[i:i + self.window_size]
#             time = timestamps[i + self.window_size // 2]

#             window_centroids = self._compute_centroids(window_X, window_y)

#             distances = self._compute_distances(
#                 self.baseline_centroids,
#                 window_centroids
#             )

#             # Weighted global score (more robust)
#             weights = np.bincount(window_y, minlength=self.n_classes)
#             weights = weights / (weights.sum() + 1e-8)

#             global_score = float(np.sum(weights * distances))
#             is_drift = global_score > self.threshold

#             all_scores.append({
#                 "timestamp": int(time),
#                 "global_score": global_score,
#                 "threshold": float(self.threshold),
#                 "is_drift": bool(is_drift),
#                 "per_label": {int(k): float(v) for k, v in enumerate(distances)}
#             })

#             for label, score in enumerate(distances):
#                 per_label_distances[label].append(float(score))

#         self.drift_scores = all_scores
#         self.per_label_scores = per_label_distances

#         return {
#             "drift_scores": all_scores,
#             "per_label_distances": per_label_distances
#         }

#     # =========================================================
#     # CORE UTILITIES
#     # =========================================================

#     def _compute_centroids(self, X, y):
#         """
#         Compute per-class centroids.
#         """
#         centroids = np.zeros((self.n_classes, X.shape[1]))

#         for label in range(self.n_classes):
#             mask = (y == label)
#             if np.any(mask):
#                 centroids[label] = X[mask].mean(axis=0)

#         return centroids

#     def _compute_distances(self, baseline, window):
#         """
#         Vectorized cosine distance between corresponding centroids.
#         """
#         return np.diag(cdist(baseline, window, metric="cosine"))

#     def _compute_threshold(self, features, labels):
#         """
#         Compute threshold using sliding windows on baseline data.
#         Threshold = mean + 3 * std
#         """

#         scores = []

#         for i in range(0, len(features) - self.window_size + 1, self.stride):

#             window_X = features[i:i + self.window_size]
#             window_y = labels[i:i + self.window_size]

#             window_centroids = self._compute_centroids(window_X, window_y)

#             distances = self._compute_distances(
#                 self.baseline_centroids,
#                 window_centroids
#             )

#             weights = np.bincount(window_y, minlength=self.n_classes)
#             weights = weights / (weights.sum() + 1e-8)

#             global_score = np.sum(weights * distances)
#             scores.append(global_score)

#         scores = np.array(scores)

#         mean = scores.mean()
#         std = scores.std()

#         logger.info(
#             f"Baseline distribution: mean={mean:.4f}, std={std:.4f}"
#         )

#         return mean + 3 * std

#     # =========================================================
#     # SUMMARY
#     # =========================================================

#     def get_drift_summary(self):

#         if not self.drift_scores:
#             return {}

#         scores = np.array([s["global_score"] for s in self.drift_scores])
#         flags = np.array([s["is_drift"] for s in self.drift_scores])

#         return {
#             "mean_drift_score": float(scores.mean()),
#             "max_drift_score": float(scores.max()),
#             "min_drift_score": float(scores.min()),
#             "drift_frequency": float(flags.mean()),
#             "n_drift_events": int(flags.sum()),
#             "total_windows": int(len(scores))
#         }








# """
# Enhanced DriftLens Adapter with Pattern Classification.
# Production-grade implementation with improved drift pattern differentiation.

# Key Improvements:
# - Multi-metric distance computation
# - Pattern-specific feature extraction
# - Advanced threshold calibration
# - Drift pattern classification
# - Comprehensive result analysis
# """

# import numpy as np
# from typing import Dict, List, Tuple, Optional, Any, Union
# import logging
# from scipy.spatial.distance import cdist
# from scipy import stats, signal
# from sklearn.preprocessing import StandardScaler
# from sklearn.decomposition import PCA
# import warnings
# from collections import deque
# import json

# try:
#     from driftlens import DriftLens
#     DRIFTLENS_AVAILABLE = True
# except ImportError:
#     DRIFTLENS_AVAILABLE = False
#     # Create dummy class for type hints
#     class DriftLens:
#         pass

# logger = logging.getLogger(__name__)


# class DriftPattern:
#     """Enum-like class for drift pattern types."""
#     CLEAN = "clean"
#     SUDDEN = "sudden"
#     INCREMENTAL = "incremental"
#     PERIODIC = "periodic"
#     RECURRENT = "recurrent"
#     UNKNOWN = "unknown"


# class DriftLensAdapter:
#     """
#     Enhanced adapter for DriftLens concept drift detection with pattern classification.
    
#     Provides both real DriftLens implementation and optimized custom fallback
#     with baseline estimation, threshold computation, online drift detection,
#     and drift pattern classification.
#     """
    
#     def __init__(self, config: Dict[str, Any]) -> None:
#         """
#         Initialize DriftLens adapter with configuration.
        
#         Args:
#             config: Configuration dictionary containing:
#                 - driftlens.window_size: Size of sliding window
#                 - driftlens.stride: Stride for sliding window
#                 - driftlens.threshold_percentile: Percentile for threshold computation
#                 - driftlens.threshold_multiplier: Multiplier for adaptive threshold
#                 - driftlens.use_adaptive_threshold: Whether to use adaptive threshold
#                 - driftlens.pattern_classification: Enable pattern classification
#         """
#         self.config = config
#         self.window_size = int(config['driftlens']['window_size'])
#         self.stride = int(config['driftlens']['stride'])
#         self.threshold_percentile = float(config['driftlens'].get('threshold_percentile', 95))
#         self.threshold_multiplier = float(config['driftlens'].get('threshold_multiplier', 3.5))
#         self.use_adaptive_threshold = config['driftlens'].get('use_adaptive_threshold', True)
#         self.enable_pattern_classification = config['driftlens'].get('pattern_classification', True)
        
#         # Validate configuration
#         self._validate_config()
        
#         # Initialize DriftLens if available
#         self.driftlens = DriftLens() if DRIFTLENS_AVAILABLE else None
        
#         # Baseline statistics
#         self.baseline_centroids: Optional[np.ndarray] = None
#         self.baseline_stats: Dict[str, float] = {}
#         self.threshold: Optional[float] = None
#         self.adaptive_thresholds: List[float] = []
#         self.n_classes: Optional[int] = None
#         self.feature_dim: Optional[int] = None
        
#         # Results storage
#         self.drift_scores: List[Dict] = []
#         self.per_label_scores: Dict[int, List[float]] = {}
#         self.drift_history: deque = deque(maxlen=1000)
#         self.pattern_history: List[str] = []
        
#         # Pattern templates for classification
#         self.pattern_templates: Dict[str, Dict] = {}
#         self.pattern_classifier = None
#         self.feature_scaler = StandardScaler()
        
#         logger.info(f"DriftLens adapter initialized ({'real' if DRIFTLENS_AVAILABLE else 'custom'})")
#         logger.info(f"Window size: {self.window_size}, Stride: {self.stride}")
#         logger.info(f"Threshold: percentile={self.threshold_percentile}, multiplier={self.threshold_multiplier}")
#         logger.info(f"Adaptive threshold: {self.use_adaptive_threshold}, Pattern classification: {self.enable_pattern_classification}")
    
#     def _validate_config(self) -> None:
#         """Validate configuration parameters."""
#         if self.window_size <= 0:
#             raise ValueError(f"Window size must be positive, got {self.window_size}")
#         if self.stride <= 0:
#             raise ValueError(f"Stride must be positive, got {self.stride}")
#         if not 0 < self.threshold_percentile < 100:
#             raise ValueError(f"Threshold percentile must be between 0 and 100, got {self.threshold_percentile}")
#         if self.threshold_multiplier <= 0:
#             raise ValueError(f"Threshold multiplier must be positive, got {self.threshold_multiplier}")
    
#     def _validate_input_data(self, features: np.ndarray, labels: np.ndarray, 
#                             allow_empty_classes: bool = False) -> None:
#         """
#         Validate input data for consistency.
        
#         Args:
#             features: Feature matrix of shape (n_samples, n_features)
#             labels: Label array of shape (n_samples,)
#             allow_empty_classes: If True, allow classes with no samples
            
#         Raises:
#             ValueError: If validation fails
#         """
#         if not isinstance(features, np.ndarray) or not isinstance(labels, np.ndarray):
#             raise TypeError("Features and labels must be numpy arrays")
        
#         if features.ndim != 2:
#             raise ValueError(f"Features must be 2D array, got shape {features.shape}")
        
#         if labels.ndim != 1:
#             raise ValueError(f"Labels must be 1D array, got shape {labels.shape}")
        
#         if len(features) != len(labels):
#             raise ValueError(f"Features length ({len(features)}) != labels length ({len(labels)})")
        
#         if len(features) == 0:
#             raise ValueError("Empty input data")
        
#         if len(features) < self.window_size:
#             raise ValueError(f"Input length ({len(features)}) < window size ({self.window_size})")
        
#         # Check for NaN or Inf values
#         if np.any(np.isnan(features)) or np.any(np.isinf(features)):
#             raise ValueError("Features contain NaN or Inf values")
        
#         # Check label range if n_classes is known
#         if self.n_classes is not None:
#             unique_labels = np.unique(labels)
#             invalid_labels = unique_labels[unique_labels >= self.n_classes]
#             if len(invalid_labels) > 0:
#                 raise ValueError(f"Labels contain values >= n_classes: {invalid_labels}")
    
#     # =========================================================
#     # OFFLINE PHASE
#     # =========================================================
    
#     def estimate_baseline(self, features: np.ndarray, labels: np.ndarray, 
#                          n_classes: int = 10) -> None:
#         """
#         Estimate baseline statistics (offline phase).
        
#         Computes per-label centroids and drift threshold from reference data.
        
#         Args:
#             features: Reference feature matrix of shape (n_samples, n_features)
#             labels: Reference labels of shape (n_samples,)
#             n_classes: Number of classes in the dataset
#         """
#         self.n_classes = n_classes
#         self.feature_dim = features.shape[1]
        
#         # Validate input
#         self._validate_input_data(features, labels, allow_empty_classes=True)
        
#         if DRIFTLENS_AVAILABLE and self.driftlens is not None:
#             try:
#                 self.driftlens.estimate_baseline(
#                     X_ref=features,
#                     y_ref=labels,
#                     n_classes=n_classes
#                 )
#                 logger.info("Real DriftLens baseline estimation successful")
#                 return
#             except Exception as e:
#                 logger.warning(f"Real DriftLens baseline estimation failed: {e}. Using custom implementation.")
        
#         logger.info("Using enhanced custom baseline estimation")
        
#         # Compute baseline centroids
#         self.baseline_centroids = self._compute_centroids(features, labels)
        
#         # Compute baseline statistics
#         self.baseline_stats = self._compute_baseline_statistics(features, labels)
        
#         # Precompute threshold
#         self.threshold = self._compute_enhanced_threshold(features, labels)
        
#         # Initialize pattern templates if enabled
#         if self.enable_pattern_classification:
#             self._initialize_pattern_templates()
        
#         logger.info(f"Baseline ready. Threshold = {self.threshold:.4f}")
#         logger.info(f"Baseline distribution: mean={self.baseline_stats['mean']:.4f}, "
#                    f"std={self.baseline_stats['std']:.4f}")
#         logger.info(f"Baseline centroids shape: {self.baseline_centroids.shape}")
    
#     def _compute_baseline_statistics(self, features: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
#         """
#         Compute comprehensive baseline statistics.
        
#         Args:
#             features: Reference features
#             labels: Reference labels
            
#         Returns:
#             Dictionary of baseline statistics
#         """
#         stats_dict = {}
        
#         # Self-comparison to estimate natural variation
#         scores = []
#         n_samples = min(100, len(features) - self.window_size)
        
#         for _ in range(n_samples):
#             start = np.random.randint(0, len(features) - self.window_size)
#             window_X = features[start:start + self.window_size]
#             window_y = labels[start:start + self.window_size]
            
#             window_centroids = self._compute_centroids(window_X, window_y)
#             distances = self._compute_distances_multimetric(
#                 self.baseline_centroids,
#                 window_centroids
#             )
#             scores.append(np.mean(distances['combined']))
        
#         scores = np.array(scores)
#         stats_dict['mean'] = float(np.mean(scores))
#         stats_dict['std'] = float(np.std(scores))
#         stats_dict['min'] = float(np.min(scores))
#         stats_dict['max'] = float(np.max(scores))
#         stats_dict['p95'] = float(np.percentile(scores, 95))
#         stats_dict['p99'] = float(np.percentile(scores, 99))
        
#         return stats_dict
    
#     def _compute_enhanced_threshold(self, features: np.ndarray, labels: np.ndarray) -> float:
#         """
#         Compute enhanced threshold using multiple methods.
        
#         Args:
#             features: Reference features
#             labels: Reference labels
            
#         Returns:
#             Threshold value
#         """
#         # Ensure we have enough samples
#         max_start = len(features) - self.window_size
#         if max_start <= 0:
#             raise ValueError(f"Not enough samples for threshold computation")
        
#         # Method 1: Percentile-based threshold
#         n_samples = min(100, max_start)
#         scores = np.zeros(n_samples)
        
#         for i in range(n_samples):
#             start = np.random.randint(0, max_start)
#             sample_X = features[start:start + self.window_size]
#             sample_y = labels[start:start + self.window_size]
            
#             sample_centroids = self._compute_centroids(sample_X, sample_y)
#             distances = self._compute_distances_multimetric(
#                 self.baseline_centroids,
#                 sample_centroids
#             )
            
#             valid_distances = distances['combined'][~np.isnan(distances['combined'])]
#             scores[i] = np.mean(valid_distances) if len(valid_distances) > 0 else 0.0
        
#         percentile_threshold = float(np.percentile(scores, self.threshold_percentile))
        
#         # Method 2: Statistical threshold (mean + multiplier * std)
#         statistical_threshold = self.baseline_stats['mean'] + self.threshold_multiplier * self.baseline_stats['std']
        
#         # Method 3: Max-based threshold
#         max_threshold = self.baseline_stats['max'] * 1.2
        
#         if self.use_adaptive_threshold:
#             # Use weighted combination
#             final_threshold = (
#                 0.3 * percentile_threshold +
#                 0.5 * statistical_threshold +
#                 0.2 * max_threshold
#             )
#         else:
#             final_threshold = percentile_threshold
        
#         logger.debug(f"Threshold components: percentile={percentile_threshold:.4f}, "
#                     f"statistical={statistical_threshold:.4f}, max={max_threshold:.4f}")
        
#         return final_threshold
    
#     # =========================================================
#     # ONLINE PHASE
#     # =========================================================
    
#     def detect_drift_online(self, new_features: np.ndarray, new_labels: np.ndarray,
#                            timestamps: Optional[np.ndarray] = None) -> Dict[str, Any]:
#         """
#         Detect drift in streaming data with pattern classification.
        
#         Args:
#             new_features: New feature matrix of shape (n_samples, n_features)
#             new_labels: New labels of shape (n_samples,)
#             timestamps: Optional timestamps for each sample
            
#         Returns:
#             Dictionary containing drift scores, per-label distances, and pattern info
#         """
#         # Validate state
#         if self.baseline_centroids is None or self.threshold is None:
#             raise RuntimeError("Baseline must be estimated before online detection")
        
#         # Validate input
#         self._validate_input_data(new_features, new_labels, allow_empty_classes=True)
        
#         if new_features.shape[1] != self.feature_dim:
#             raise ValueError(f"Feature dimension mismatch: expected {self.feature_dim}, got {new_features.shape[1]}")
        
#         # Create timestamps if not provided
#         if timestamps is None:
#             timestamps = np.arange(len(new_features))
#         else:
#             timestamps = np.asarray(timestamps)
#             if len(timestamps) != len(new_features):
#                 raise ValueError(f"Timestamps length ({len(timestamps)}) != features length ({len(new_features)}")
        
#         # Use real DriftLens if available
#         if DRIFTLENS_AVAILABLE and self.driftlens is not None:
#             try:
#                 return self._detect_with_realdriftlens(new_features, new_labels, timestamps)
#             except Exception as e:
#                 logger.warning(f"Real DriftLens detection failed: {e}. Falling back to custom implementation.")
        
#         # Use enhanced custom implementation
#         return self._detect_custom_enhanced(new_features, new_labels, timestamps)
    
#     def _detect_with_realdriftlens(self, features: np.ndarray, labels: np.ndarray,
#                                    timestamps: np.ndarray) -> Dict[str, Any]:
#         """
#         Detect drift using real DriftLens implementation.
#         """
#         results = self.driftlens.detect_drift(
#             X_new=features,
#             y_new=labels,
#             timestamps=timestamps
#         )
#         return results
    
#     def _detect_custom_enhanced(self, features: np.ndarray, labels: np.ndarray,
#                                timestamps: np.ndarray) -> Dict[str, Any]:
#         """
#         Detect drift using enhanced custom implementation with pattern classification.
#         """
#         # Pre-allocate results list
#         n_windows = max(0, (len(features) - self.window_size) // self.stride + 1)
#         all_scores = [None] * n_windows
        
#         # Initialize per-label storage
#         per_label_distances = {i: [] for i in range(self.n_classes)}
        
#         # Store all window scores for pattern analysis
#         window_scores = []
#         window_timestamps = []
        
#         # Process windows
#         for idx, i in enumerate(range(0, len(features) - self.window_size + 1, self.stride)):
#             # Extract window data
#             window_X = features[i:i + self.window_size]
#             window_y = labels[i:i + self.window_size]
#             time = timestamps[i + self.window_size // 2]
            
#             # Compute centroids for current window
#             window_centroids = self._compute_centroids(window_X, window_y)
            
#             # Compute multiple distance metrics
#             distances = self._compute_distances_multimetric(
#                 self.baseline_centroids,
#                 window_centroids
#             )
            
#             # Compute global scores
#             global_score_cosine = float(np.mean(distances['cosine'][~np.isnan(distances['cosine'])]))
#             global_score_euclidean = float(np.mean(distances['euclidean'][~np.isnan(distances['euclidean'])]))
#             global_score_combined = float(np.mean(distances['combined'][~np.isnan(distances['combined'])]))
            
#             # Adaptive threshold
#             if self.use_adaptive_threshold and len(self.adaptive_thresholds) > 10:
#                 recent_scores = [s['global_score'] for s in self.drift_scores[-10:]]
#                 adaptive_threshold = np.mean(recent_scores) + 2 * np.std(recent_scores)
#                 current_threshold = max(self.threshold, adaptive_threshold)
#                 self.adaptive_thresholds.append(current_threshold)
#             else:
#                 current_threshold = self.threshold
            
#             is_drift = global_score_combined > current_threshold
            
#             # Store window data
#             window_scores.append(global_score_combined)
#             window_timestamps.append(time)
            
#             # Store results
#             all_scores[idx] = {
#                 "timestamp": int(time),
#                 "global_score": global_score_combined,
#                 "global_score_cosine": global_score_cosine,
#                 "global_score_euclidean": global_score_euclidean,
#                 "threshold": float(current_threshold),
#                 "base_threshold": float(self.threshold),
#                 "is_drift": bool(is_drift),
#                 "per_label_cosine": {int(k): float(v) for k, v in enumerate(distances['cosine']) if not np.isnan(v)},
#                 "per_label_euclidean": {int(k): float(v) for k, v in enumerate(distances['euclidean']) if not np.isnan(v)},
#                 "per_label_combined": {int(k): float(v) for k, v in enumerate(distances['combined']) if not np.isnan(v)}
#             }
            
#             # Update per-label distances (using combined metric)
#             for label, score in enumerate(distances['combined']):
#                 if not np.isnan(score):
#                     per_label_distances[label].append(float(score))
        
#         # Filter out None values
#         self.drift_scores = [s for s in all_scores if s is not None]
#         self.per_label_scores = per_label_distances
        
#         # Update drift history
#         for score in self.drift_scores:
#             self.drift_history.append(score['global_score'])
        
#         # Perform pattern classification if enabled and enough windows
#         pattern_info = {}
#         if self.enable_pattern_classification and len(self.drift_scores) >= 20:
#             pattern_info = self._classify_drift_pattern(window_scores, window_timestamps)
#             self.pattern_history.append(pattern_info.get('pattern', DriftPattern.UNKNOWN))
        
#         return {
#             "drift_scores": self.drift_scores,
#             "per_label_distances": per_label_distances,
#             "pattern_analysis": pattern_info,
#             "baseline_stats": self.baseline_stats
#         }
    
#     # =========================================================
#     # ENHANCED DISTANCE COMPUTATION
#     # =========================================================
    
#     def _compute_distances_multimetric(self, baseline: np.ndarray, window: np.ndarray) -> Dict[str, np.ndarray]:
#         """
#         Compute multiple distance metrics between centroids.
        
#         Args:
#             baseline: Baseline centroids of shape (n_classes, n_features)
#             window: Window centroids of shape (n_classes, n_features)
            
#         Returns:
#             Dictionary with different distance metrics
#         """
#         # Handle cases where centroids are all zeros
#         baseline_norm = np.linalg.norm(baseline, axis=1)
#         window_norm = np.linalg.norm(window, axis=1)
        
#         # Valid mask for cosine distance (both vectors non-zero)
#         valid_cosine = (baseline_norm > 1e-10) & (window_norm > 1e-10)
        
#         # Valid mask for euclidean distance (at least one non-zero? Actually euclidean works with zeros)
#         valid_euclidean = ~np.isnan(baseline_norm) & ~np.isnan(window_norm)
        
#         # Initialize result arrays
#         cosine_dist = np.full(self.n_classes, np.nan)
#         euclidean_dist = np.full(self.n_classes, np.nan)
#         combined_dist = np.full(self.n_classes, np.nan)
        
#         # Compute cosine distance for valid pairs
#         if np.any(valid_cosine):
#             dot_product = np.sum(baseline[valid_cosine] * window[valid_cosine], axis=1)
#             similarity = dot_product / (baseline_norm[valid_cosine] * window_norm[valid_cosine])
#             # Clip to avoid numerical issues
#             similarity = np.clip(similarity, -1.0, 1.0)
#             cosine_dist[valid_cosine] = 1 - similarity
        
#         # Compute euclidean distance for all pairs
#         if np.any(valid_euclidean):
#             euclidean_raw = np.linalg.norm(baseline - window, axis=1)
#             # Normalize to 0-1 range based on feature space diameter
#             max_dist = np.sqrt(2 * self.feature_dim)  # Theoretical max for normalized features
#             euclidean_dist = euclidean_raw / max_dist
#             euclidean_dist = np.clip(euclidean_dist, 0, 1)
        
#         # Compute combined distance (weighted average)
#         valid_combined = ~np.isnan(cosine_dist) & ~np.isnan(euclidean_dist)
#         if np.any(valid_combined):
#             combined_dist[valid_combined] = (
#                 0.6 * cosine_dist[valid_combined] + 
#                 0.4 * euclidean_dist[valid_combined]
#             )
        
#         return {
#             'cosine': cosine_dist,
#             'euclidean': euclidean_dist,
#             'combined': combined_dist
#         }
    
#     def _compute_centroids(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
#         """
#         Compute per-class centroids efficiently.
        
#         Args:
#             X: Feature matrix of shape (n_samples, n_features)
#             y: Label array of shape (n_samples,)
            
#         Returns:
#             Centroids matrix of shape (n_classes, n_features)
#         """
#         centroids = np.zeros((self.n_classes, X.shape[1]), dtype=X.dtype)
#         class_counts = np.zeros(self.n_classes, dtype=int)
        
#         # Compute centroids for each class
#         for label in range(self.n_classes):
#             mask = (y == label)
#             count = np.sum(mask)
#             class_counts[label] = count
            
#             if count > 0:
#                 centroids[label] = X[mask].mean(axis=0)
#             else:
#                 # For empty classes, keep zeros but log at debug level
#                 logger.debug(f"Class {label} has no samples in current window")
        
#         return centroids
    
#     # =========================================================
#     # PATTERN CLASSIFICATION
#     # =========================================================
    
#     def _initialize_pattern_templates(self) -> None:
#         """Initialize templates for different drift patterns."""
#         self.pattern_templates = {
#             DriftPattern.CLEAN: {
#                 'mean': 0.05,
#                 'std': 0.01,
#                 'slope': 0.0,
#                 'periodicity': 0.0,
#                 'change_points': 0,
#                 'autocorrelation': 0.9
#             },
#             DriftPattern.SUDDEN: {
#                 'mean': 0.35,
#                 'std': 0.15,
#                 'slope': 0.0,
#                 'periodicity': 0.1,
#                 'change_points': 1,
#                 'autocorrelation': 0.3
#             },
#             DriftPattern.INCREMENTAL: {
#                 'mean': 0.30,
#                 'std': 0.10,
#                 'slope': 0.001,
#                 'periodicity': 0.1,
#                 'change_points': 0,
#                 'autocorrelation': 0.8
#             },
#             DriftPattern.PERIODIC: {
#                 'mean': 0.25,
#                 'std': 0.20,
#                 'slope': 0.0,
#                 'periodicity': 0.8,
#                 'change_points': 0,
#                 'autocorrelation': 0.4
#             }
#         }
    
#     def _extract_pattern_features(self, scores: List[float], timestamps: List[int]) -> Dict[str, float]:
#         """
#         Extract features from drift score sequence for pattern classification.
        
#         Args:
#             scores: List of drift scores
#             timestamps: List of timestamps
            
#         Returns:
#             Dictionary of pattern features
#         """
#         scores_array = np.array(scores)
#         n = len(scores_array)
        
#         if n < 10:
#             return {}
        
#         # Basic statistics
#         features = {
#             'mean': float(np.mean(scores_array)),
#             'std': float(np.std(scores_array)),
#             'min': float(np.min(scores_array)),
#             'max': float(np.max(scores_array)),
#             'range': float(np.max(scores_array) - np.min(scores_array)),
#             'cv': float(np.std(scores_array) / (np.mean(scores_array) + 1e-8)),  # Coefficient of variation
#         }
        
#         # Trend features
#         if n > 2:
#             x = np.arange(n)
#             slope, intercept = np.polyfit(x, scores_array, 1)
#             features['slope'] = float(slope)
            
#             # Residuals from linear fit
#             trend_line = slope * x + intercept
#             residuals = scores_array - trend_line
#             features['trend_r2'] = float(1 - np.var(residuals) / (np.var(scores_array) + 1e-8))
        
#         # Change point detection
#         if n > 5:
#             # Simple change point detection using rolling statistics
#             rolling_mean = np.array([np.mean(scores_array[max(0, i-5):i+1]) for i in range(n)])
#             rolling_std = np.array([np.std(scores_array[max(0, i-5):i+1]) for i in range(n)])
            
#             # Detect significant changes
#             changes = np.where(np.abs(np.diff(rolling_mean)) > 2 * np.mean(rolling_std[1:]))[0]
#             features['change_points'] = int(len(changes))
        
#         # Periodicity analysis
#         if n > 20:
#             # Use FFT to find dominant frequencies
#             fft = np.fft.fft(scores_array - np.mean(scores_array))
#             power = np.abs(fft)[:n//2]
            
#             if len(power) > 1:
#                 # Look for peaks in frequency domain
#                 power_normalized = power / (np.max(power) + 1e-8)
#                 peak_indices = signal.find_peaks(power_normalized, height=0.3)[0]
                
#                 # Measure periodicity as strength of dominant frequency
#                 if len(peak_indices) > 0:
#                     features['periodicity'] = float(power_normalized[peak_indices[0]])
#                 else:
#                     features['periodicity'] = 0.0
                
#                 # Number of significant frequency components
#                 features['n_freq_components'] = int(len(peak_indices))
        
#         # Autocorrelation features
#         if n > 10:
#             # Compute autocorrelation at lag 1
#             autocorr = np.corrcoef(scores_array[:-1], scores_array[1:])[0, 1]
#             features['autocorrelation'] = float(autocorr if not np.isnan(autocorr) else 0.0)
            
#             # Partial autocorrelation at lag 2 (approximate)
#             if n > 11:
#                 # Remove lag-1 effect
#                 residuals = scores_array[2:] - 0.5 * scores_array[1:-1]
#                 pacf = np.corrcoef(residuals[:-1], residuals[1:])[0, 1]
#                 features['pacf_lag2'] = float(pacf if not np.isnan(pacf) else 0.0)
        
#         # Distribution shape
#         if n > 5:
#             # Skewness and kurtosis
#             features['skewness'] = float(stats.skew(scores_array))
#             features['kurtosis'] = float(stats.kurtosis(scores_array))
        
#         return features
    
#     def _classify_drift_pattern(self, scores: List[float], timestamps: List[int]) -> Dict[str, Any]:
#         """
#         Classify the drift pattern based on score sequence.
        
#         Args:
#             scores: List of drift scores
#             timestamps: List of timestamps
            
#         Returns:
#             Dictionary with pattern classification results
#         """
#         features = self._extract_pattern_features(scores, timestamps)
        
#         if not features:
#             return {'pattern': DriftPattern.UNKNOWN, 'confidence': 0.0}
        
#         # Calculate similarity to each pattern template
#         similarities = {}
#         for pattern, template in self.pattern_templates.items():
#             similarity = self._calculate_pattern_similarity(features, template)
#             similarities[pattern] = similarity
        
#         # Find best matching pattern
#         best_pattern = max(similarities, key=similarities.get)
#         confidence = similarities[best_pattern]
        
#         # Additional pattern-specific checks
#         if best_pattern == DriftPattern.CLEAN and features.get('mean', 1) > 0.15:
#             # If mean is too high, it's probably not clean
#             best_pattern = DriftPattern.UNKNOWN
#             confidence *= 0.5
        
#         # Check for drift if pattern is not clean
#         has_drift = best_pattern != DriftPattern.CLEAN and features.get('mean', 0) > self.threshold
        
#         return {
#             'pattern': best_pattern,
#             'confidence': float(confidence),
#             'has_drift': has_drift,
#             'features': features,
#             'similarities': similarities
#         }
    
#     def _calculate_pattern_similarity(self, features: Dict, template: Dict) -> float:
#         """
#         Calculate similarity between extracted features and pattern template.
        
#         Args:
#             features: Extracted features dictionary
#             template: Pattern template dictionary
            
#         Returns:
#             Similarity score between 0 and 1
#         """
#         common_keys = set(features.keys()) & set(template.keys())
        
#         if not common_keys:
#             return 0.0
        
#         similarities = []
#         for key in common_keys:
#             if key in ['mean', 'std', 'slope', 'periodicity', 'autocorrelation']:
#                 # For continuous features, use inverse relative difference
#                 f_val = features[key]
#                 t_val = template[key]
                
#                 # Handle different scales
#                 if key == 'mean':
#                     scale = 0.5
#                 elif key == 'std':
#                     scale = 0.3
#                 elif key == 'slope':
#                     scale = 0.01
#                 else:
#                     scale = 1.0
                
#                 # Calculate similarity based on distance
#                 diff = abs(f_val - t_val) / (scale + 1e-8)
#                 similarity = 1.0 / (1.0 + diff)
#                 similarities.append(similarity)
            
#             elif key in ['change_points', 'n_freq_components']:
#                 # For count features
#                 similarity = 1.0 if features[key] == template[key] else 0.5
#                 similarities.append(similarity)
        
#         return float(np.mean(similarities)) if similarities else 0.0
    
#     # =========================================================
#     # SUMMARY AND UTILITIES
#     # =========================================================
    
#     def get_drift_summary(self) -> Dict[str, Any]:
#         """
#         Get comprehensive summary statistics of drift detection results.
        
#         Returns:
#             Dictionary with summary statistics
#         """
#         if not self.drift_scores:
#             return {
#                 "status": "No drift scores available",
#                 "mean_drift_score": 0.0,
#                 "max_drift_score": 0.0,
#                 "min_drift_score": 0.0,
#                 "drift_frequency": 0.0,
#                 "n_drift_events": 0,
#                 "total_windows": 0
#             }
        
#         scores = np.array([s["global_score"] for s in self.drift_scores])
#         flags = np.array([s["is_drift"] for s in self.drift_scores])
        
#         # Calculate drift metrics
#         drift_events = np.where(flags)[0]
#         drift_durations = []
        
#         if len(drift_events) > 0:
#             # Calculate drift durations (consecutive windows with drift)
#             current_duration = 1
#             for i in range(1, len(drift_events)):
#                 if drift_events[i] == drift_events[i-1] + 1:
#                     current_duration += 1
#                 else:
#                     drift_durations.append(current_duration)
#                     current_duration = 1
#             drift_durations.append(current_duration)
        
#         summary = {
#             "status": "success",
#             "mean_drift_score": float(scores.mean()),
#             "max_drift_score": float(scores.max()),
#             "min_drift_score": float(scores.min()),
#             "std_drift_score": float(scores.std()),
#             "drift_frequency": float(flags.mean()),
#             "n_drift_events": int(flags.sum()),
#             "total_windows": int(len(scores)),
#             "threshold": float(self.threshold) if self.threshold else None,
#             "drift_durations": {
#                 "mean": float(np.mean(drift_durations)) if drift_durations else 0,
#                 "max": int(np.max(drift_durations)) if drift_durations else 0,
#                 "min": int(np.min(drift_durations)) if drift_durations else 0
#             },
#             "baseline_stats": self.baseline_stats
#         }
        
#         # Add pattern analysis if available
#         if self.pattern_history:
#             pattern_counts = {}
#             for pattern in self.pattern_history:
#                 pattern_counts[pattern] = pattern_counts.get(pattern, 0) + 1
            
#             total_patterns = len(self.pattern_history)
#             summary["pattern_distribution"] = {
#                 pattern: count / total_patterns 
#                 for pattern, count in pattern_counts.items()
#             }
        
#         return summary
    
#     def get_class_drift_summary(self) -> Dict[int, Dict[str, float]]:
#         """
#         Get per-class drift statistics.
        
#         Returns:
#             Dictionary mapping class indices to drift statistics
#         """
#         summary = {}
        
#         for class_idx, distances in self.per_label_scores.items():
#             if distances:
#                 dist_array = np.array(distances)
#                 summary[class_idx] = {
#                     "mean_distance": float(dist_array.mean()),
#                     "max_distance": float(dist_array.max()),
#                     "min_distance": float(dist_array.min()),
#                     "std_distance": float(dist_array.std()),
#                     "p95_distance": float(np.percentile(dist_array, 95)),
#                     "n_measurements": len(distances)
#                 }
#             else:
#                 summary[class_idx] = {
#                     "mean_distance": 0.0,
#                     "max_distance": 0.0,
#                     "min_distance": 0.0,
#                     "std_distance": 0.0,
#                     "p95_distance": 0.0,
#                     "n_measurements": 0,
#                     "note": "No measurements for this class"
#                 }
        
#         return summary
    
#     def get_most_affected_classes(self, top_k: int = 5) -> List[Tuple[int, float]]:
#         """
#         Get the classes most affected by drift.
        
#         Args:
#             top_k: Number of top classes to return
            
#         Returns:
#             List of (class_idx, drift_distance) tuples
#         """
#         class_means = {}
#         for class_idx, distances in self.per_label_scores.items():
#             if distances:
#                 class_means[class_idx] = float(np.mean(distances))
        
#         sorted_classes = sorted(class_means.items(), key=lambda x: x[1], reverse=True)
#         return sorted_classes[:top_k]
    
#     def export_results(self, filepath: str) -> None:
#         """
#         Export drift detection results to JSON file.
        
#         Args:
#             filepath: Path to save results
#         """
#         results = {
#             "summary": self.get_drift_summary(),
#             "class_summary": self.get_class_drift_summary(),
#             "most_affected": self.get_most_affected_classes(),
#             "threshold": float(self.threshold) if self.threshold else None,
#             "baseline_stats": self.baseline_stats,
#             "config": self.config
#         }
        
#         # Add drift scores (limited to avoid huge files)
#         if self.drift_scores:
#             # Only include essential fields
#             results["drift_scores_sample"] = [
#                 {
#                     "timestamp": s["timestamp"],
#                     "global_score": s["global_score"],
#                     "is_drift": s["is_drift"]
#                 }
#                 for s in self.drift_scores[::max(1, len(self.drift_scores)//100)]
#             ]
        
#         with open(filepath, 'w') as f:
#             json.dump(results, f, indent=2)
        
#         logger.info(f"Results exported to {filepath}")
    
#     def reset(self) -> None:
#         """Reset drift scores while keeping baseline statistics."""
#         self.drift_scores = []
#         self.per_label_scores = {}
#         self.drift_history.clear()
#         self.pattern_history = []
#         self.adaptive_thresholds = []
#         logger.info("Drift scores reset")





























































































# """
# Enhanced DriftLens Adapter with Pattern Classification.
# Production-grade implementation with improved drift pattern differentiation.

# Key Improvements:
# - Multi-metric distance computation
# - Pattern-specific feature extraction
# - Advanced threshold calibration
# - Drift pattern classification
# - Comprehensive result analysis
# """

# import numpy as np
# from typing import Dict, List, Tuple, Optional, Any, Union
# import logging
# from scipy.spatial.distance import cdist
# from scipy import stats, signal
# from sklearn.preprocessing import StandardScaler
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.model_selection import train_test_split
# import warnings
# from collections import deque
# import json
# from dataclasses import dataclass, asdict

# try:
#     from driftlens import DriftLens
#     DRIFTLENS_AVAILABLE = True
# except ImportError:
#     DRIFTLENS_AVAILABLE = False
#     # Create dummy class for type hints
#     class DriftLens:
#         pass

# logger = logging.getLogger(__name__)


# class DriftPattern:
#     """Enum-like class for drift pattern types."""
#     CLEAN = "clean"
#     SUDDEN = "sudden"
#     INCREMENTAL = "incremental"
#     PERIODIC = "periodic"
#     RECURRENT = "recurrent"
#     MIXED = "mixed"
#     UNKNOWN = "unknown"


# @dataclass
# class PatternFeatures:
#     """Container for pattern features."""
#     mean: float = 0.0
#     std: float = 0.0
#     cv: float = 0.0
#     slope: float = 0.0
#     slope_pvalue: float = 1.0
#     r_squared: float = 0.0
#     change_points: int = 0
#     change_point_magnitude: float = 0.0
#     periodicity: float = 0.0
#     dominant_freq: float = 0.0
#     autocorr_lag1: float = 0.0
#     autocorr_lag5: float = 0.0
#     partial_autocorr: float = 0.0
#     skewness: float = 0.0
#     kurtosis: float = 0.0
#     entropy: float = 0.0
#     hurst_exponent: float = 0.5
#     zero_crossing_rate: float = 0.0
#     peak_count: int = 0
#     valley_count: int = 0
#     rising_edges: int = 0
#     falling_edges: int = 0
    
#     def to_dict(self) -> Dict:
#         return asdict(self)
    
#     def to_array(self) -> np.ndarray:
#         return np.array([getattr(self, field) for field in self.__annotations__.keys()])


# class DriftLensAdapter:
#     """
#     Enhanced adapter for DriftLens concept drift detection with pattern classification.
    
#     Provides both real DriftLens implementation and optimized custom fallback
#     with baseline estimation, threshold computation, online drift detection,
#     and drift pattern classification.
#     """
    
#     def __init__(self, config: Dict[str, Any]) -> None:
#         """
#         Initialize DriftLens adapter with configuration.
        
#         Args:
#             config: Configuration dictionary containing:
#                 - driftlens.window_size: Size of sliding window
#                 - driftlens.stride: Stride for sliding window
#                 - driftlens.threshold_percentile: Percentile for threshold computation
#                 - driftlens.threshold_multiplier: Multiplier for adaptive threshold
#                 - driftlens.use_adaptive_threshold: Whether to use adaptive threshold
#                 - driftlens.pattern_classification: Enable pattern classification
#                 - driftlens.min_windows_for_pattern: Minimum windows for pattern analysis
#         """
#         self.config = config
#         self.window_size = int(config['driftlens']['window_size'])
#         self.stride = int(config['driftlens']['stride'])
#         self.threshold_percentile = float(config['driftlens'].get('threshold_percentile', 95))
#         self.threshold_multiplier = float(config['driftlens'].get('threshold_multiplier', 4.0))  # Increased from 3.5
#         self.use_adaptive_threshold = config['driftlens'].get('use_adaptive_threshold', True)
#         self.enable_pattern_classification = config['driftlens'].get('pattern_classification', True)
#         self.min_windows_for_pattern = config['driftlens'].get('min_windows_for_pattern', 30)
        
#         # Validate configuration
#         self._validate_config()
        
#         # Initialize DriftLens if available
#         self.driftlens = DriftLens() if DRIFTLENS_AVAILABLE else None
        
#         # Baseline statistics
#         self.baseline_centroids: Optional[np.ndarray] = None
#         self.baseline_stats: Dict[str, float] = {}
#         self.threshold: Optional[float] = None
#         self.adaptive_thresholds: List[float] = []
#         self.n_classes: Optional[int] = None
#         self.feature_dim: Optional[int] = None
        
#         # Results storage
#         self.drift_scores: List[Dict] = []
#         self.per_label_scores: Dict[int, List[float]] = {}
#         self.drift_history: deque = deque(maxlen=1000)
#         self.pattern_history: List[str] = []
#         self.pattern_confidence_history: List[float] = []
        
#         # Pattern classification components
#         self.pattern_templates: Dict[str, PatternFeatures] = {}
#         self.pattern_classifier: Optional[RandomForestClassifier] = None
#         self.feature_scaler = StandardScaler()
#         self.is_classifier_trained = False
#         self.training_features: List[np.ndarray] = []
#         self.training_labels: List[str] = []
        
#         logger.info(f"DriftLens adapter initialized ({'real' if DRIFTLENS_AVAILABLE else 'custom'})")
#         logger.info(f"Window size: {self.window_size}, Stride: {self.stride}")
#         logger.info(f"Threshold: percentile={self.threshold_percentile}, multiplier={self.threshold_multiplier}")
#         logger.info(f"Adaptive threshold: {self.use_adaptive_threshold}, Pattern classification: {self.enable_pattern_classification}")
    
#     def _validate_config(self) -> None:
#         """Validate configuration parameters."""
#         if self.window_size <= 0:
#             raise ValueError(f"Window size must be positive, got {self.window_size}")
#         if self.stride <= 0:
#             raise ValueError(f"Stride must be positive, got {self.stride}")
#         if not 0 < self.threshold_percentile < 100:
#             raise ValueError(f"Threshold percentile must be between 0 and 100, got {self.threshold_percentile}")
#         if self.threshold_multiplier <= 0:
#             raise ValueError(f"Threshold multiplier must be positive, got {self.threshold_multiplier}")
    
#     def _validate_input_data(self, features: np.ndarray, labels: np.ndarray, 
#                             allow_empty_classes: bool = False) -> None:
#         """
#         Validate input data for consistency.
        
#         Args:
#             features: Feature matrix of shape (n_samples, n_features)
#             labels: Label array of shape (n_samples,)
#             allow_empty_classes: If True, allow classes with no samples
            
#         Raises:
#             ValueError: If validation fails
#         """
#         if not isinstance(features, np.ndarray) or not isinstance(labels, np.ndarray):
#             raise TypeError("Features and labels must be numpy arrays")
        
#         if features.ndim != 2:
#             raise ValueError(f"Features must be 2D array, got shape {features.shape}")
        
#         if labels.ndim != 1:
#             raise ValueError(f"Labels must be 1D array, got shape {labels.shape}")
        
#         if len(features) != len(labels):
#             raise ValueError(f"Features length ({len(features)}) != labels length ({len(labels)})")
        
#         if len(features) == 0:
#             raise ValueError("Empty input data")
        
#         if len(features) < self.window_size:
#             raise ValueError(f"Input length ({len(features)}) < window size ({self.window_size})")
        
#         # Check for NaN or Inf values
#         if np.any(np.isnan(features)) or np.any(np.isinf(features)):
#             raise ValueError("Features contain NaN or Inf values")
        
#         # Check label range if n_classes is known
#         if self.n_classes is not None:
#             unique_labels = np.unique(labels)
#             invalid_labels = unique_labels[unique_labels >= self.n_classes]
#             if len(invalid_labels) > 0:
#                 raise ValueError(f"Labels contain values >= n_classes: {invalid_labels}")
    
#     # =========================================================
#     # OFFLINE PHASE
#     # =========================================================
    
#     def estimate_baseline(self, features: np.ndarray, labels: np.ndarray, 
#                          n_classes: int = 10) -> None:
#         """
#         Estimate baseline statistics (offline phase).
        
#         Computes per-label centroids and drift threshold from reference data.
        
#         Args:
#             features: Reference feature matrix of shape (n_samples, n_features)
#             labels: Reference labels of shape (n_samples,)
#             n_classes: Number of classes in the dataset
#         """
#         self.n_classes = n_classes
#         self.feature_dim = features.shape[1]
        
#         # Validate input
#         self._validate_input_data(features, labels, allow_empty_classes=True)
        
#         if DRIFTLENS_AVAILABLE and self.driftlens is not None:
#             try:
#                 self.driftlens.estimate_baseline(
#                     X_ref=features,
#                     y_ref=labels,
#                     n_classes=n_classes
#                 )
#                 logger.info("Real DriftLens baseline estimation successful")
#                 return
#             except Exception as e:
#                 logger.warning(f"Real DriftLens baseline estimation failed: {e}. Using custom implementation.")
        
#         logger.info("Using enhanced custom baseline estimation")
        
#         # Compute baseline centroids
#         self.baseline_centroids = self._compute_centroids(features, labels)
        
#         # Compute baseline statistics
#         self.baseline_stats = self._compute_baseline_statistics(features, labels)
        
#         # Precompute threshold
#         self.threshold = self._compute_enhanced_threshold(features, labels)
        
#         # Initialize pattern templates if enabled
#         if self.enable_pattern_classification:
#             self._initialize_pattern_templates()
        
#         logger.info(f"Baseline ready. Threshold = {self.threshold:.4f}")
#         logger.info(f"Baseline distribution: mean={self.baseline_stats['mean']:.4f}, "
#                    f"std={self.baseline_stats['std']:.4f}")
#         logger.info(f"Baseline centroids shape: {self.baseline_centroids.shape}")
    
#     def _compute_baseline_statistics(self, features: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
#         """
#         Compute comprehensive baseline statistics.
        
#         Args:
#             features: Reference features
#             labels: Reference labels
            
#         Returns:
#             Dictionary of baseline statistics
#         """
#         stats_dict = {}
        
#         # Self-comparison to estimate natural variation
#         scores = []
#         n_samples = min(200, len(features) - self.window_size)  # Increased from 100
        
#         for _ in range(n_samples):
#             start = np.random.randint(0, len(features) - self.window_size)
#             window_X = features[start:start + self.window_size]
#             window_y = labels[start:start + self.window_size]
            
#             window_centroids = self._compute_centroids(window_X, window_y)
#             distances = self._compute_distances_multimetric(
#                 self.baseline_centroids,
#                 window_centroids
#             )
#             scores.append(np.mean(distances['combined']))
        
#         scores = np.array(scores)
#         stats_dict['mean'] = float(np.mean(scores))
#         stats_dict['std'] = float(np.std(scores))
#         stats_dict['min'] = float(np.min(scores))
#         stats_dict['max'] = float(np.max(scores))
#         stats_dict['p95'] = float(np.percentile(scores, 95))
#         stats_dict['p99'] = float(np.percentile(scores, 99))
#         stats_dict['median'] = float(np.median(scores))
#         stats_dict['iqr'] = float(np.percentile(scores, 75) - np.percentile(scores, 25))
        
#         return stats_dict
    
#     def _compute_enhanced_threshold(self, features: np.ndarray, labels: np.ndarray) -> float:
#         """
#         Compute enhanced threshold using multiple methods.
        
#         Args:
#             features: Reference features
#             labels: Reference labels
            
#         Returns:
#             Threshold value
#         """
#         # Ensure we have enough samples
#         max_start = len(features) - self.window_size
#         if max_start <= 0:
#             raise ValueError(f"Not enough samples for threshold computation")
        
#         # Method 1: Percentile-based threshold
#         n_samples = min(200, max_start)  # Increased from 100
#         scores = np.zeros(n_samples)
        
#         for i in range(n_samples):
#             start = np.random.randint(0, max_start)
#             sample_X = features[start:start + self.window_size]
#             sample_y = labels[start:start + self.window_size]
            
#             sample_centroids = self._compute_centroids(sample_X, sample_y)
#             distances = self._compute_distances_multimetric(
#                 self.baseline_centroids,
#                 sample_centroids
#             )
            
#             valid_distances = distances['combined'][~np.isnan(distances['combined'])]
#             scores[i] = np.mean(valid_distances) if len(valid_distances) > 0 else 0.0
        
#         percentile_threshold = float(np.percentile(scores, self.threshold_percentile))
        
#         # Method 2: Statistical threshold (mean + multiplier * std) - MORE CONSERVATIVE
#         statistical_threshold = self.baseline_stats['mean'] + self.threshold_multiplier * self.baseline_stats['std']
        
#         # Method 3: IQR-based threshold
#         iqr_threshold = self.baseline_stats['median'] + 3 * self.baseline_stats['iqr']
        
#         # Method 4: Max-based threshold with higher margin
#         max_threshold = self.baseline_stats['max'] * 1.5  # Increased from 1.2
        
#         if self.use_adaptive_threshold:
#             # Use weighted combination with higher weight on statistical
#             final_threshold = (
#                 0.2 * percentile_threshold +
#                 0.5 * statistical_threshold +
#                 0.2 * iqr_threshold +
#                 0.1 * max_threshold
#             )
#         else:
#             final_threshold = percentile_threshold
        
#         logger.debug(f"Threshold components: percentile={percentile_threshold:.4f}, "
#                     f"statistical={statistical_threshold:.4f}, iqr={iqr_threshold:.4f}, "
#                     f"max={max_threshold:.4f}, final={final_threshold:.4f}")
        
#         return final_threshold
    
#     # =========================================================
#     # ONLINE PHASE
#     # =========================================================
    
#     def detect_drift_online(self, new_features: np.ndarray, new_labels: np.ndarray,
#                            timestamps: Optional[np.ndarray] = None) -> Dict[str, Any]:
#         """
#         Detect drift in streaming data with pattern classification.
        
#         Args:
#             new_features: New feature matrix of shape (n_samples, n_features)
#             new_labels: New labels of shape (n_samples,)
#             timestamps: Optional timestamps for each sample
            
#         Returns:
#             Dictionary containing drift scores, per-label distances, and pattern info
#         """
#         # Validate state
#         if self.baseline_centroids is None or self.threshold is None:
#             raise RuntimeError("Baseline must be estimated before online detection")
        
#         # Validate input
#         self._validate_input_data(new_features, new_labels, allow_empty_classes=True)
        
#         if new_features.shape[1] != self.feature_dim:
#             raise ValueError(f"Feature dimension mismatch: expected {self.feature_dim}, got {new_features.shape[1]}")
        
#         # Create timestamps if not provided
#         if timestamps is None:
#             timestamps = np.arange(len(new_features))
#         else:
#             timestamps = np.asarray(timestamps)
#             if len(timestamps) != len(new_features):
#                 raise ValueError(f"Timestamps length ({len(timestamps)}) != features length ({len(new_features)})")
        
#         # Use real DriftLens if available
#         if DRIFTLENS_AVAILABLE and self.driftlens is not None:
#             try:
#                 return self._detect_with_realdriftlens(new_features, new_labels, timestamps)
#             except Exception as e:
#                 logger.warning(f"Real DriftLens detection failed: {e}. Falling back to custom implementation.")
        
#         # Use enhanced custom implementation
#         return self._detect_custom_enhanced(new_features, new_labels, timestamps)
    
#     def _detect_with_realdriftlens(self, features: np.ndarray, labels: np.ndarray,
#                                    timestamps: np.ndarray) -> Dict[str, Any]:
#         """
#         Detect drift using real DriftLens implementation.
#         """
#         results = self.driftlens.detect_drift(
#             X_new=features,
#             y_new=labels,
#             timestamps=timestamps
#         )
#         return results
    
#     def _detect_custom_enhanced(self, features: np.ndarray, labels: np.ndarray,
#                                timestamps: np.ndarray) -> Dict[str, Any]:
#         """
#         Detect drift using enhanced custom implementation with pattern classification.
#         """
#         # Pre-allocate results list
#         n_windows = max(0, (len(features) - self.window_size) // self.stride + 1)
#         all_scores = [None] * n_windows
        
#         # Initialize per-label storage
#         per_label_distances = {i: [] for i in range(self.n_classes)}
        
#         # Store all window scores for pattern analysis
#         window_scores = []
#         window_timestamps = []
        
#         # Process windows
#         for idx, i in enumerate(range(0, len(features) - self.window_size + 1, self.stride)):
#             # Extract window data
#             window_X = features[i:i + self.window_size]
#             window_y = labels[i:i + self.window_size]
#             time = timestamps[i + self.window_size // 2]
            
#             # Compute centroids for current window
#             window_centroids = self._compute_centroids(window_X, window_y)
            
#             # Compute multiple distance metrics
#             distances = self._compute_distances_multimetric(
#                 self.baseline_centroids,
#                 window_centroids
#             )
            
#             # Compute global scores
#             global_score_cosine = float(np.mean(distances['cosine'][~np.isnan(distances['cosine'])]))
#             global_score_euclidean = float(np.mean(distances['euclidean'][~np.isnan(distances['euclidean'])]))
#             global_score_combined = float(np.mean(distances['combined'][~np.isnan(distances['combined'])]))
            
#             # Adaptive threshold with exponential moving average
#             if self.use_adaptive_threshold and len(self.adaptive_thresholds) > 10:
#                 recent_scores = [s['global_score'] for s in self.drift_scores[-10:]]
#                 recent_mean = np.mean(recent_scores)
#                 recent_std = np.std(recent_scores)
                
#                 # Use EMA for smoother adaptation
#                 ema_alpha = 0.3
#                 if len(self.adaptive_thresholds) > 0:
#                     prev_adaptive = self.adaptive_thresholds[-1]
#                     adaptive_threshold = ema_alpha * (recent_mean + 2 * recent_std) + (1 - ema_alpha) * prev_adaptive
#                 else:
#                     adaptive_threshold = recent_mean + 2 * recent_std
                
#                 current_threshold = max(self.threshold, adaptive_threshold * 0.9)  # Slightly lower bound
#                 self.adaptive_thresholds.append(current_threshold)
#             else:
#                 current_threshold = self.threshold
            
#             is_drift = global_score_combined > current_threshold
            
#             # Store window data
#             window_scores.append(global_score_combined)
#             window_timestamps.append(time)
            
#             # Store results
#             all_scores[idx] = {
#                 "timestamp": int(time),
#                 "global_score": global_score_combined,
#                 "global_score_cosine": global_score_cosine,
#                 "global_score_euclidean": global_score_euclidean,
#                 "threshold": float(current_threshold),
#                 "base_threshold": float(self.threshold),
#                 "is_drift": bool(is_drift),
#                 "per_label_cosine": {int(k): float(v) for k, v in enumerate(distances['cosine']) if not np.isnan(v)},
#                 "per_label_euclidean": {int(k): float(v) for k, v in enumerate(distances['euclidean']) if not np.isnan(v)},
#                 "per_label_combined": {int(k): float(v) for k, v in enumerate(distances['combined']) if not np.isnan(v)}
#             }
            
#             # Update per-label distances (using combined metric)
#             for label, score in enumerate(distances['combined']):
#                 if not np.isnan(score):
#                     per_label_distances[label].append(float(score))
        
#         # Filter out None values
#         self.drift_scores = [s for s in all_scores if s is not None]
#         self.per_label_scores = per_label_distances
        
#         # Update drift history
#         for score in self.drift_scores:
#             self.drift_history.append(score['global_score'])
        
#         # Perform pattern classification if enabled and enough windows
#         pattern_info = {}
#         if self.enable_pattern_classification and len(self.drift_scores) >= self.min_windows_for_pattern:
#             pattern_info = self._classify_drift_pattern_enhanced(window_scores, window_timestamps)
#             self.pattern_history.append(pattern_info.get('pattern', DriftPattern.UNKNOWN))
#             self.pattern_confidence_history.append(pattern_info.get('confidence', 0.0))
        
#         return {
#             "drift_scores": self.drift_scores,
#             "per_label_distances": per_label_distances,
#             "pattern_analysis": pattern_info,
#             "baseline_stats": self.baseline_stats,
#             "threshold": self.threshold,
#             "adaptive_thresholds": self.adaptive_thresholds[-10:] if self.adaptive_thresholds else []
#         }
    
#     # =========================================================
#     # ENHANCED DISTANCE COMPUTATION
#     # =========================================================
    
#     def _compute_distances_multimetric(self, baseline: np.ndarray, window: np.ndarray) -> Dict[str, np.ndarray]:
#         """
#         Compute multiple distance metrics between centroids.
        
#         Args:
#             baseline: Baseline centroids of shape (n_classes, n_features)
#             window: Window centroids of shape (n_classes, n_features)
            
#         Returns:
#             Dictionary with different distance metrics
#         """
#         # Handle cases where centroids are all zeros
#         baseline_norm = np.linalg.norm(baseline, axis=1)
#         window_norm = np.linalg.norm(window, axis=1)
        
#         # Valid mask for cosine distance (both vectors non-zero)
#         valid_cosine = (baseline_norm > 1e-10) & (window_norm > 1e-10)
        
#         # Initialize result arrays
#         cosine_dist = np.full(self.n_classes, np.nan)
#         euclidean_dist = np.full(self.n_classes, np.nan)
#         mahalanobis_dist = np.full(self.n_classes, np.nan)
#         combined_dist = np.full(self.n_classes, np.nan)
        
#         # Compute cosine distance for valid pairs
#         if np.any(valid_cosine):
#             dot_product = np.sum(baseline[valid_cosine] * window[valid_cosine], axis=1)
#             similarity = dot_product / (baseline_norm[valid_cosine] * window_norm[valid_cosine])
#             # Clip to avoid numerical issues
#             similarity = np.clip(similarity, -1.0, 1.0)
#             cosine_dist[valid_cosine] = 1 - similarity
        
#         # Compute euclidean distance for all pairs
#         euclidean_raw = np.linalg.norm(baseline - window, axis=1)
#         # Normalize to 0-1 range based on feature space diameter
#         max_dist = np.sqrt(2 * self.feature_dim)  # Theoretical max for normalized features
#         euclidean_dist = euclidean_raw / max_dist
#         euclidean_dist = np.clip(euclidean_dist, 0, 1)
        
#         # Compute combined distance with adaptive weights based on data quality
#         valid_combined = ~np.isnan(cosine_dist) & (euclidean_dist <= 1.0)
        
#         if np.any(valid_combined):
#             # Adaptive weights: more weight on cosine for high-dimensional data
#             cosine_weight = 0.7
#             euclidean_weight = 0.3
            
#             combined_dist[valid_combined] = (
#                 cosine_weight * cosine_dist[valid_combined] + 
#                 euclidean_weight * euclidean_dist[valid_combined]
#             )
        
#         return {
#             'cosine': cosine_dist,
#             'euclidean': euclidean_dist,
#             'combined': combined_dist
#         }
    
#     def _compute_centroids(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
#         """
#         Compute per-class centroids efficiently.
        
#         Args:
#             X: Feature matrix of shape (n_samples, n_features)
#             y: Label array of shape (n_samples,)
            
#         Returns:
#             Centroids matrix of shape (n_classes, n_features)
#         """
#         centroids = np.zeros((self.n_classes, X.shape[1]), dtype=X.dtype)
#         class_counts = np.zeros(self.n_classes, dtype=int)
        
#         # Compute centroids for each class
#         for label in range(self.n_classes):
#             mask = (y == label)
#             count = np.sum(mask)
#             class_counts[label] = count
            
#             if count > 0:
#                 centroids[label] = X[mask].mean(axis=0)
#             else:
#                 # For empty classes, keep zeros
#                 pass
        
#         return centroids
    
#     # =========================================================
#     # ENHANCED PATTERN CLASSIFICATION
#     # =========================================================
    
#     def _initialize_pattern_templates(self) -> None:
#         """Initialize templates for different drift patterns with realistic values."""
#         self.pattern_templates = {
#             DriftPattern.CLEAN: PatternFeatures(
#                 mean=0.08,  # Based on your baseline mean of 0.0844
#                 std=0.01,
#                 cv=0.125,
#                 slope=0.0,
#                 slope_pvalue=0.5,
#                 r_squared=0.0,
#                 change_points=0,
#                 change_point_magnitude=0.0,
#                 periodicity=0.0,
#                 dominant_freq=0.0,
#                 autocorr_lag1=0.9,
#                 autocorr_lag5=0.7,
#                 partial_autocorr=0.8,
#                 skewness=0.0,
#                 kurtosis=-0.5,
#                 entropy=2.0,
#                 hurst_exponent=0.5,
#                 zero_crossing_rate=0.01,
#                 peak_count=1,
#                 valley_count=1,
#                 rising_edges=0,
#                 falling_edges=0
#             ),
#             DriftPattern.SUDDEN: PatternFeatures(
#                 mean=0.35,  # Based on your sudden drift scores
#                 std=0.15,
#                 cv=0.43,
#                 slope=0.0,
#                 slope_pvalue=0.5,
#                 r_squared=0.0,
#                 change_points=1,
#                 change_point_magnitude=0.25,
#                 periodicity=0.1,
#                 dominant_freq=0.0,
#                 autocorr_lag1=0.3,
#                 autocorr_lag5=0.2,
#                 partial_autocorr=0.2,
#                 skewness=0.5,
#                 kurtosis=-0.8,
#                 entropy=3.5,
#                 hurst_exponent=0.3,
#                 zero_crossing_rate=0.1,
#                 peak_count=2,
#                 valley_count=1,
#                 rising_edges=1,
#                 falling_edges=0
#             ),
#             DriftPattern.INCREMENTAL: PatternFeatures(
#                 mean=0.30,
#                 std=0.10,
#                 cv=0.33,
#                 slope=0.002,
#                 slope_pvalue=0.01,
#                 r_squared=0.7,
#                 change_points=0,
#                 change_point_magnitude=0.0,
#                 periodicity=0.1,
#                 dominant_freq=0.0,
#                 autocorr_lag1=0.8,
#                 autocorr_lag5=0.6,
#                 partial_autocorr=0.5,
#                 skewness=0.2,
#                 kurtosis=-0.3,
#                 entropy=3.0,
#                 hurst_exponent=0.7,
#                 zero_crossing_rate=0.05,
#                 peak_count=1,
#                 valley_count=1,
#                 rising_edges=len(self.drift_scores)//10 if self.drift_scores else 5,
#                 falling_edges=0
#             ),
#             DriftPattern.PERIODIC: PatternFeatures(
#                 mean=0.25,
#                 std=0.20,
#                 cv=0.8,
#                 slope=0.0,
#                 slope_pvalue=0.5,
#                 r_squared=0.0,
#                 change_points=2,
#                 change_point_magnitude=0.15,
#                 periodicity=0.8,
#                 dominant_freq=0.05,
#                 autocorr_lag1=0.4,
#                 autocorr_lag5=0.3,
#                 partial_autocorr=0.3,
#                 skewness=0.0,
#                 kurtosis=-1.2,
#                 entropy=4.0,
#                 hurst_exponent=0.4,
#                 zero_crossing_rate=0.2,
#                 peak_count=len(self.drift_scores)//20 if self.drift_scores else 3,
#                 valley_count=len(self.drift_scores)//20 if self.drift_scores else 3,
#                 rising_edges=len(self.drift_scores)//10 if self.drift_scores else 5,
#                 falling_edges=len(self.drift_scores)//10 if self.drift_scores else 5
#             ),
#             DriftPattern.RECURRENT: PatternFeatures(
#                 mean=0.28,
#                 std=0.18,
#                 cv=0.64,
#                 slope=0.0,
#                 slope_pvalue=0.5,
#                 r_squared=0.0,
#                 change_points=2,
#                 change_point_magnitude=0.2,
#                 periodicity=0.6,
#                 dominant_freq=0.02,
#                 autocorr_lag1=0.5,
#                 autocorr_lag5=0.4,
#                 partial_autocorr=0.4,
#                 skewness=0.1,
#                 kurtosis=-0.9,
#                 entropy=3.8,
#                 hurst_exponent=0.45,
#                 zero_crossing_rate=0.15,
#                 peak_count=2,
#                 valley_count=2,
#                 rising_edges=2,
#                 falling_edges=2
#             )
#         }
    
#     def _extract_pattern_features_enhanced(self, scores: List[float], timestamps: List[int]) -> PatternFeatures:
#         """
#         Extract comprehensive features from drift score sequence for pattern classification.
        
#         Args:
#             scores: List of drift scores
#             timestamps: List of timestamps
            
#         Returns:
#             PatternFeatures object with extracted features
#         """
#         scores_array = np.array(scores)
#         n = len(scores_array)
        
#         if n < 10:
#             return PatternFeatures()
        
#         features = PatternFeatures()
        
#         # Basic statistics
#         features.mean = float(np.mean(scores_array))
#         features.std = float(np.std(scores_array))
#         features.cv = float(features.std / (features.mean + 1e-8))
        
#         # Trend analysis with statistical significance
#         if n > 2:
#             x = np.arange(n)
#             slope, intercept, r_value, p_value, std_err = stats.linregress(x, scores_array)
#             features.slope = float(slope)
#             features.slope_pvalue = float(p_value)
#             features.r_squared = float(r_value ** 2)
        
#         # Advanced change point detection using multiple methods
#         if n > 20:
#             # Method 1: Rolling window statistics
#             window = min(10, n // 10)
#             rolling_mean = np.array([np.mean(scores_array[max(0, i-window):i+1]) for i in range(n)])
#             rolling_std = np.array([np.std(scores_array[max(0, i-window):i+1]) for i in range(n)])
            
#             # Detect significant changes
#             changes = np.where(np.abs(np.diff(rolling_mean)) > 2.5 * np.mean(rolling_std[1:]))[0]
#             features.change_points = int(len(changes))
            
#             if len(changes) > 0:
#                 features.change_point_magnitude = float(np.mean(np.abs(np.diff(rolling_mean)[changes])))
            
#             # Method 2: CUSUM for change detection
#             if n > 30:
#                 mean = np.mean(scores_array[:20])
#                 cusum = np.cumsum(scores_array - mean)
#                 cusum_changes = np.where(np.abs(np.diff(cusum)) > 3 * np.std(cusum))[0]
#                 features.change_points = max(features.change_points, int(len(cusum_changes)))
        
#         # Periodicity analysis using FFT and autocorrelation
#         if n > 30:
#             # FFT-based periodicity
#             fft = np.fft.fft(scores_array - features.mean)
#             power = np.abs(fft)[:n//2]
            
#             if len(power) > 2:
#                 power_normalized = power / (np.max(power) + 1e-8)
                
#                 # Find peaks in frequency domain
#                 peak_indices = signal.find_peaks(power_normalized, height=0.2, distance=3)[0]
                
#                 if len(peak_indices) > 0:
#                     features.periodicity = float(np.max(power_normalized[peak_indices]))
#                     features.dominant_freq = float(peak_indices[0] / n) if peak_indices[0] > 0 else 0.0
            
#             # Autocorrelation features
#             autocorr = np.correlate(scores_array - features.mean, scores_array - features.mean, mode='full')
#             autocorr = autocorr[n-1:] / (autocorr[n-1] + 1e-8)
            
#             if len(autocorr) > 5:
#                 features.autocorr_lag1 = float(autocorr[1]) if len(autocorr) > 1 else 0.0
#                 features.autocorr_lag5 = float(autocorr[5]) if len(autocorr) > 5 else 0.0
            
#             # Partial autocorrelation at lag 1
#             if n > 10:
#                 # Yule-Walker approximation for PACF at lag 1
#                 phi1 = autocorr[1]
#                 features.partial_autocorr = float(phi1)
        
#         # Distribution shape
#         if n > 5:
#             features.skewness = float(stats.skew(scores_array))
#             features.kurtosis = float(stats.kurtosis(scores_array))
            
#             # Entropy (measure of randomness)
#             hist, _ = np.histogram(scores_array, bins=min(20, n//2))
#             hist = hist / (np.sum(hist) + 1e-8)
#             features.entropy = float(-np.sum(hist * np.log(hist + 1e-8)))
        
#         # Hurst exponent (long-range dependence)
#         if n > 50:
#             try:
#                 features.hurst_exponent = self._compute_hurst_exponent(scores_array)
#             except:
#                 features.hurst_exponent = 0.5
        
#         # Zero crossing rate (frequency of changes)
#         centered = scores_array - np.mean(scores_array)
#         zero_crossings = np.where(np.diff(np.signbit(centered)))[0]
#         features.zero_crossing_rate = float(len(zero_crossings) / n)
        
#         # Peak and valley detection
#         if n > 10:
#             # Find peaks (local maxima)
#             peaks = signal.find_peaks(scores_array, distance=5)[0]
#             features.peak_count = int(len(peaks))
            
#             # Find valleys (local minima)
#             valleys = signal.find_peaks(-scores_array, distance=5)[0]
#             features.valley_count = int(len(valleys))
            
#             # Count significant rising and falling edges
#             diff_scores = np.diff(scores_array)
#             features.rising_edges = int(np.sum(diff_scores > 0.05))
#             features.falling_edges = int(np.sum(diff_scores < -0.05))
        
#         return features
    
#     def _compute_hurst_exponent(self, ts: np.ndarray) -> float:
#         """Compute Hurst exponent for time series."""
#         lags = range(2, min(20, len(ts)//2))
#         tau = [np.std(np.subtract(ts[lag:], ts[:-lag])) for lag in lags]
        
#         # Handle potential zeros or NaNs
#         tau = [t for t in tau if t > 0 and not np.isnan(t)]
        
#         if len(tau) < 2:
#             return 0.5
        
#         # Linear fit to log-log plot
#         m = np.polyfit(np.log(lags[:len(tau)]), np.log(tau), 1)
#         hurst = m[0]
        
#         return float(np.clip(hurst, 0, 1))
    
#     def _classify_drift_pattern_enhanced(self, scores: List[float], timestamps: List[int]) -> Dict[str, Any]:
#         """
#         Enhanced drift pattern classification using multiple methods.
        
#         Args:
#             scores: List of drift scores
#             timestamps: List of timestamps
            
#         Returns:
#             Dictionary with pattern classification results
#         """
#         # Extract features
#         features = self._extract_pattern_features_enhanced(scores, timestamps)
        
#         # Method 1: Template matching
#         template_similarities = {}
#         for pattern, template in self.pattern_templates.items():
#             similarity = self._calculate_pattern_similarity_enhanced(features, template)
#             template_similarities[pattern] = similarity
        
#         # Method 2: Rule-based classification
#         rule_based_pattern = self._rule_based_classification(features, scores)
#         rule_based_confidence = 0.7 if rule_based_pattern != DriftPattern.UNKNOWN else 0.3
        
#         # Method 3: ML-based classification if classifier is trained
#         ml_pattern = DriftPattern.UNKNOWN
#         ml_confidence = 0.0
        
#         if self.is_classifier_trained and self.pattern_classifier is not None:
#             try:
#                 feature_array = features.to_array().reshape(1, -1)
#                 feature_scaled = self.feature_scaler.transform(feature_array)
                
#                 # Get prediction probabilities
#                 proba = self.pattern_classifier.predict_proba(feature_scaled)[0]
#                 pred_idx = np.argmax(proba)
#                 ml_confidence = float(proba[pred_idx])
                
#                 # Map index to pattern
#                 classes = self.pattern_classifier.classes_
#                 if pred_idx < len(classes):
#                     ml_pattern = classes[pred_idx]
#             except Exception as e:
#                 logger.debug(f"ML classification failed: {e}")
        
#         # Ensemble decision with weighted voting
#         weights = {
#             'template': 0.4,
#             'rule': 0.4,
#             'ml': 0.2 if self.is_classifier_trained else 0.0
#         }
        
#         # Normalize weights if ML not available
#         if not self.is_classifier_trained:
#             weights['template'] = 0.5
#             weights['rule'] = 0.5
        
#         # Collect votes
#         pattern_votes = {}
#         for pattern in DriftPattern.__dict__.values():
#             if isinstance(pattern, str) and not pattern.startswith('_'):
#                 pattern_votes[pattern] = 0.0
        
#         # Add template matching votes
#         for pattern, similarity in template_similarities.items():
#             pattern_votes[pattern] += weights['template'] * similarity
        
#         # Add rule-based vote
#         pattern_votes[rule_based_pattern] += weights['rule'] * rule_based_confidence
        
#         # Add ML vote
#         if ml_pattern in pattern_votes:
#             pattern_votes[ml_pattern] += weights['ml'] * ml_confidence
        
#         # Find best pattern
#         best_pattern = max(pattern_votes, key=pattern_votes.get)
#         confidence = pattern_votes[best_pattern]
        
#         # Additional validation
#         if best_pattern == DriftPattern.CLEAN and features.mean > self.threshold * 0.8:
#             # If mean is close to threshold, it might not be clean
#             second_best = sorted(pattern_votes.items(), key=lambda x: x[1], reverse=True)[1]
#             if second_best[1] > 0.3:
#                 best_pattern = second_best[0]
#                 confidence = second_best[1]
        
#         # Check for mixed pattern
#         if confidence < 0.4:
#             best_pattern = DriftPattern.MIXED
#             confidence = 0.3
        
#         return {
#             'pattern': best_pattern,
#             'confidence': float(confidence),
#             'has_drift': best_pattern != DriftPattern.CLEAN,
#             'features': features.to_dict(),
#             'template_similarities': template_similarities,
#             'rule_based': rule_based_pattern,
#             'ml_prediction': ml_pattern if ml_pattern != DriftPattern.UNKNOWN else None
#         }
    
#     def _rule_based_classification(self, features: PatternFeatures, scores: List[float]) -> str:
#         """
#         Rule-based pattern classification as fallback.
        
#         Args:
#             features: Extracted pattern features
#             scores: Raw drift scores
            
#         Returns:
#             Predicted pattern
#         """
#         scores_array = np.array(scores)
#         n = len(scores_array)
        
#         # Rule 1: Clean (low mean, low std, no trend)
#         if features.mean < 0.15 and features.std < 0.05 and abs(features.slope) < 0.0005:
#             return DriftPattern.CLEAN
        
#         # Rule 2: Sudden (high std, significant change point)
#         if features.change_points >= 1 and features.change_point_magnitude > 0.2 and features.std > 0.1:
#             # Verify if it's truly sudden (sharp increase)
#             if n > 20:
#                 # Check if max occurs after change point
#                 change_idx = np.argmax(np.abs(np.diff(scores_array)))
#                 if change_idx > n // 3 and change_idx < 2 * n // 3:
#                     pre_change = np.mean(scores_array[:change_idx])
#                     post_change = np.mean(scores_array[change_idx:])
#                     if post_change - pre_change > 0.15:
#                         return DriftPattern.SUDDEN
        
#         # Rule 3: Incremental (significant positive slope, low change points)
#         if features.slope > 0.001 and features.slope_pvalue < 0.05 and features.r_squared > 0.5:
#             if features.change_points == 0:
#                 return DriftPattern.INCREMENTAL
        
#         # Rule 4: Periodic (high periodicity, multiple peaks/valleys)
#         if features.periodicity > 0.3 and features.peak_count > 2 and features.valley_count > 2:
#             # Check for alternating pattern
#             if features.autocorr_lag1 < 0.6 and features.zero_crossing_rate > 0.1:
#                 return DriftPattern.PERIODIC
        
#         # Rule 5: Recurrent (medium periodicity, multiple change points)
#         if features.change_points >= 2 and 0.2 < features.periodicity < 0.6:
#             if features.peak_count >= 2 and features.valley_count >= 2:
#                 return DriftPattern.RECURRENT
        
#         return DriftPattern.UNKNOWN
    
#     def _calculate_pattern_similarity_enhanced(self, features: PatternFeatures, template: PatternFeatures) -> float:
#         """
#         Enhanced similarity calculation between features and template.
        
#         Args:
#             features: Extracted features
#             template: Pattern template
            
#         Returns:
#             Similarity score between 0 and 1
#         """
#         # Get all feature fields
#         feature_fields = [f for f in dir(features) if not f.startswith('_') and not callable(getattr(features, f))]
        
#         similarities = []
#         weights = {
#             'mean': 0.15,
#             'std': 0.10,
#             'cv': 0.05,
#             'slope': 0.15,
#             'r_squared': 0.05,
#             'change_points': 0.10,
#             'change_point_magnitude': 0.05,
#             'periodicity': 0.10,
#             'autocorr_lag1': 0.05,
#             'autocorr_lag5': 0.03,
#             'skewness': 0.03,
#             'kurtosis': 0.02,
#             'entropy': 0.04,
#             'hurst_exponent': 0.03,
#             'zero_crossing_rate': 0.03,
#             'peak_count': 0.02
#         }
        
#         for field in feature_fields:
#             if field not in weights:
#                 continue
            
#             f_val = getattr(features, field)
#             t_val = getattr(template, field)
            
#             if field in ['change_points', 'peak_count', 'valley_count', 'rising_edges', 'falling_edges']:
#                 # For count features
#                 if t_val == 0:
#                     sim = 1.0 if abs(f_val - t_val) < 2 else 0.5
#                 else:
#                     ratio = min(f_val, t_val) / (max(f_val, t_val) + 1e-8)
#                     sim = ratio
#             else:
#                 # For continuous features
#                 # Use adaptive scaling based on feature type
#                 if field in ['mean', 'std', 'cv']:
#                     scale = max(abs(t_val) * 0.5, 0.01)
#                 elif field in ['slope', 'autocorr_lag1', 'autocorr_lag5']:
#                     scale = max(abs(t_val) * 0.3, 0.01)
#                 elif field in ['periodicity', 'r_squared']:
#                     scale = 0.2
#                 elif field in ['entropy', 'hurst_exponent']:
#                     scale = 0.3
#                 else:
#                     scale = max(abs(t_val) * 0.2, 0.01)
                
#                 # Calculate similarity using exponential decay
#                 diff = abs(f_val - t_val)
#                 sim = np.exp(-diff / scale)
            
#             similarities.append(sim * weights[field])
        
#         return float(np.sum(similarities)) / (sum(weights.values()) + 1e-8)
    
#     def train_pattern_classifier(self, features_list: List[np.ndarray], labels_list: List[str]) -> None:
#         """
#         Train a random forest classifier for pattern recognition.
        
#         Args:
#             features_list: List of feature arrays
#             labels_list: List of corresponding pattern labels
#         """
#         if len(features_list) < 10:
#             logger.warning(f"Not enough samples for training: {len(features_list)}")
#             return
        
#         # Convert to numpy arrays
#         X = np.array(features_list)
#         y = np.array(labels_list)
        
#         # Scale features
#         X_scaled = self.feature_scaler.fit_transform(X)
        
#         # Train classifier
#         self.pattern_classifier = RandomForestClassifier(
#             n_estimators=50,
#             max_depth=10,
#             random_state=42
#         )
        
#         self.pattern_classifier.fit(X_scaled, y)
#         self.is_classifier_trained = True
        
#         logger.info(f"Pattern classifier trained on {len(features_list)} samples")
    
#     def add_training_sample(self, features: PatternFeatures, pattern: str) -> None:
#         """
#         Add a training sample for the pattern classifier.
        
#         Args:
#             features: Extracted pattern features
#             pattern: True pattern label
#         """
#         self.training_features.append(features.to_array())
#         self.training_labels.append(pattern)
        
#         # Auto-train when we have enough samples
#         if len(self.training_features) >= 20 and not self.is_classifier_trained:
#             self.train_pattern_classifier(self.training_features, self.training_labels)
    
#     # =========================================================
#     # SUMMARY AND UTILITIES
#     # =========================================================
    
#     def get_drift_summary(self) -> Dict[str, Any]:
#         """
#         Get comprehensive summary statistics of drift detection results.
        
#         Returns:
#             Dictionary with summary statistics
#         """
#         if not self.drift_scores:
#             return {
#                 "status": "No drift scores available",
#                 "mean_drift_score": 0.0,
#                 "max_drift_score": 0.0,
#                 "min_drift_score": 0.0,
#                 "drift_frequency": 0.0,
#                 "n_drift_events": 0,
#                 "total_windows": 0
#             }
        
#         scores = np.array([s["global_score"] for s in self.drift_scores])
#         flags = np.array([s["is_drift"] for s in self.drift_scores])
        
#         # Calculate drift metrics
#         drift_events = np.where(flags)[0]
#         drift_durations = []
        
#         if len(drift_events) > 0:
#             # Calculate drift durations (consecutive windows with drift)
#             current_duration = 1
#             for i in range(1, len(drift_events)):
#                 if drift_events[i] == drift_events[i-1] + 1:
#                     current_duration += 1
#                 else:
#                     drift_durations.append(current_duration)
#                     current_duration = 1
#             drift_durations.append(current_duration)
        
#         # Calculate time to first drift
#         first_drift_idx = np.argmax(flags) if np.any(flags) else -1
        
#         summary = {
#             "status": "success",
#             "mean_drift_score": float(scores.mean()),
#             "median_drift_score": float(np.median(scores)),
#             "max_drift_score": float(scores.max()),
#             "min_drift_score": float(scores.min()),
#             "std_drift_score": float(scores.std()),
#             "drift_frequency": float(flags.mean()),
#             "n_drift_events": int(flags.sum()),
#             "total_windows": int(len(scores)),
#             "threshold": float(self.threshold) if self.threshold else None,
#             "first_drift_at_window": int(first_drift_idx) if first_drift_idx >= 0 else -1,
#             "drift_durations": {
#                 "mean": float(np.mean(drift_durations)) if drift_durations else 0,
#                 "max": int(np.max(drift_durations)) if drift_durations else 0,
#                 "min": int(np.min(drift_durations)) if drift_durations else 0
#             },
#             "baseline_stats": self.baseline_stats
#         }
        
#         # Add pattern analysis if available
#         if self.pattern_history:
#             pattern_counts = {}
#             pattern_confidences = {}
            
#             for i, pattern in enumerate(self.pattern_history):
#                 pattern_counts[pattern] = pattern_counts.get(pattern, 0) + 1
#                 if i < len(self.pattern_confidence_history):
#                     if pattern not in pattern_confidences:
#                         pattern_confidences[pattern] = []
#                     pattern_confidences[pattern].append(self.pattern_confidence_history[i])
            
#             total_patterns = len(self.pattern_history)
#             summary["pattern_distribution"] = {
#                 pattern: {
#                     "frequency": count / total_patterns,
#                     "avg_confidence": float(np.mean(pattern_confidences[pattern])) if pattern in pattern_confidences else 0.0
#                 }
#                 for pattern, count in pattern_counts.items()
#             }
            
#             # Most common pattern
#             if pattern_counts:
#                 summary["dominant_pattern"] = max(pattern_counts, key=pattern_counts.get)
        
#         return summary
    
#     def get_class_drift_summary(self) -> Dict[int, Dict[str, float]]:
#         """
#         Get per-class drift statistics.
        
#         Returns:
#             Dictionary mapping class indices to drift statistics
#         """
#         summary = {}
        
#         for class_idx, distances in self.per_label_scores.items():
#             if distances:
#                 dist_array = np.array(distances)
#                 summary[class_idx] = {
#                     "mean_distance": float(dist_array.mean()),
#                     "median_distance": float(np.median(dist_array)),
#                     "max_distance": float(dist_array.max()),
#                     "min_distance": float(dist_array.min()),
#                     "std_distance": float(dist_array.std()),
#                     "p95_distance": float(np.percentile(dist_array, 95)),
#                     "n_measurements": len(distances)
#                 }
#             else:
#                 summary[class_idx] = {
#                     "mean_distance": 0.0,
#                     "median_distance": 0.0,
#                     "max_distance": 0.0,
#                     "min_distance": 0.0,
#                     "std_distance": 0.0,
#                     "p95_distance": 0.0,
#                     "n_measurements": 0,
#                     "note": "No measurements for this class"
#                 }
        
#         return summary
    
#     def get_most_affected_classes(self, top_k: int = 5) -> List[Tuple[int, float]]:
#         """
#         Get the classes most affected by drift.
        
#         Args:
#             top_k: Number of top classes to return
            
#         Returns:
#             List of (class_idx, drift_distance) tuples
#         """
#         class_means = {}
#         for class_idx, distances in self.per_label_scores.items():
#             if distances:
#                 class_means[class_idx] = float(np.mean(distances))
        
#         sorted_classes = sorted(class_means.items(), key=lambda x: x[1], reverse=True)
#         return sorted_classes[:top_k]
    
#     def export_results(self, filepath: str) -> None:
#         """
#         Export drift detection results to JSON file.
        
#         Args:
#             filepath: Path to save results
#         """
#         results = {
#             "summary": self.get_drift_summary(),
#             "class_summary": self.get_class_drift_summary(),
#             "most_affected": self.get_most_affected_classes(),
#             "threshold": float(self.threshold) if self.threshold else None,
#             "baseline_stats": self.baseline_stats,
#             "config": self.config,
#             "pattern_history": self.pattern_history[-100:] if self.pattern_history else [],
#             "pattern_confidence": [float(c) for c in self.pattern_confidence_history[-100:]] if self.pattern_confidence_history else []
#         }
        
#         # Add drift scores (limited to avoid huge files)
#         if self.drift_scores:
#             # Sample every 10th score for large sequences
#             sample_rate = max(1, len(self.drift_scores) // 100)
#             results["drift_scores_sample"] = [
#                 {
#                     "timestamp": s["timestamp"],
#                     "global_score": s["global_score"],
#                     "is_drift": s["is_drift"]
#                 }
#                 for i, s in enumerate(self.drift_scores) if i % sample_rate == 0
#             ]
        
#         with open(filepath, 'w') as f:
#             json.dump(results, f, indent=2)
        
#         logger.info(f"Results exported to {filepath}")
    
#     def reset(self) -> None:
#         """Reset drift scores while keeping baseline statistics."""
#         self.drift_scores = []
#         self.per_label_scores = {}
#         self.drift_history.clear()
#         self.pattern_history = []
#         self.pattern_confidence_history = []
#         self.adaptive_thresholds = []
#         logger.info("Drift scores reset")


"""
Enhanced DriftLens Adapter with Pattern Classification.
Production-grade implementation with improved drift pattern differentiation.

Key Improvements:
- Multi-metric distance computation
- Pattern-specific feature extraction
- Advanced threshold calibration
- Drift pattern classification
- Comprehensive result analysis
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
from scipy.spatial.distance import cdist
from scipy import stats, signal
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import warnings
from collections import deque
import json
from dataclasses import dataclass, asdict

try:
    from driftlens import DriftLens
    DRIFTLENS_AVAILABLE = True
except ImportError:
    DRIFTLENS_AVAILABLE = False
    # Create dummy class for type hints
    class DriftLens:
        pass

logger = logging.getLogger(__name__)


class DriftPattern:
    """Enum-like class for drift pattern types."""
    CLEAN = "clean"
    SUDDEN = "sudden"
    INCREMENTAL = "incremental"
    PERIODIC = "periodic"
    RECURRENT = "recurrent"
    MIXED = "mixed"
    UNKNOWN = "unknown"


@dataclass
class PatternFeatures:
    """Container for pattern features."""
    mean: float = 0.0
    std: float = 0.0
    cv: float = 0.0
    slope: float = 0.0
    slope_pvalue: float = 1.0
    r_squared: float = 0.0
    change_points: int = 0
    change_point_magnitude: float = 0.0
    periodicity: float = 0.0
    dominant_freq: float = 0.0
    autocorr_lag1: float = 0.0
    autocorr_lag5: float = 0.0
    partial_autocorr: float = 0.0
    skewness: float = 0.0
    kurtosis: float = 0.0
    entropy: float = 0.0
    hurst_exponent: float = 0.5
    zero_crossing_rate: float = 0.0
    peak_count: int = 0
    valley_count: int = 0
    rising_edges: int = 0
    falling_edges: int = 0
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    def to_array(self) -> np.ndarray:
        return np.array([getattr(self, field) for field in self.__annotations__.keys()])


class DriftLensAdapter:
    """
    Enhanced adapter for DriftLens concept drift detection with pattern classification.
    
    Provides both real DriftLens implementation and optimized custom fallback
    with baseline estimation, threshold computation, online drift detection,
    and drift pattern classification.
    """
    
    def __init__(self, config: Dict[str, Any]) -> None:
        """
        Initialize DriftLens adapter with configuration.
        
        Args:
            config: Configuration dictionary containing:
                - driftlens.window_size: Size of sliding window
                - driftlens.stride: Stride for sliding window
                - driftlens.threshold_percentile: Percentile for threshold computation
                - driftlens.threshold_multiplier: Multiplier for adaptive threshold
                - driftlens.use_adaptive_threshold: Whether to use adaptive threshold
                - driftlens.pattern_classification: Enable pattern classification
                - driftlens.min_windows_for_pattern: Minimum windows for pattern analysis
        """
        self.config = config
        self.window_size = int(config['driftlens']['window_size'])
        self.stride = int(config['driftlens']['stride'])
        self.threshold_percentile = float(config['driftlens'].get('threshold_percentile', 95))
        self.threshold_multiplier = float(config['driftlens'].get('threshold_multiplier', 8.0))
        self.use_adaptive_threshold = config['driftlens'].get('use_adaptive_threshold', True)
        self.enable_pattern_classification = config['driftlens'].get('pattern_classification', True)
        self.min_windows_for_pattern = config['driftlens'].get('min_windows_for_pattern', 30)
        
        # Validate configuration
        self._validate_config()
        
        # Initialize DriftLens if available
        self.driftlens = DriftLens() if DRIFTLENS_AVAILABLE else None
        
        # Baseline statistics
        self.baseline_centroids: Optional[np.ndarray] = None
        self.baseline_stats: Dict[str, float] = {}
        self.threshold: Optional[float] = None
        self.adaptive_thresholds: List[float] = []
        self.n_classes: Optional[int] = None
        self.feature_dim: Optional[int] = None
        
        # Results storage
        self.drift_scores: List[Dict] = []
        self.per_label_scores: Dict[int, List[float]] = {}
        self.drift_history: deque = deque(maxlen=1000)
        self.pattern_history: List[str] = []
        self.pattern_confidence_history: List[float] = []
        
        # Pattern classification components
        self.pattern_templates: Dict[str, PatternFeatures] = {}
        self.pattern_classifier: Optional[RandomForestClassifier] = None
        self.feature_scaler = StandardScaler()
        self.is_classifier_trained = False
        self.training_features: List[np.ndarray] = []
        self.training_labels: List[str] = []
        
        logger.info(f"DriftLens adapter initialized ({'real' if DRIFTLENS_AVAILABLE else 'custom'})")
        logger.info(f"Window size: {self.window_size}, Stride: {self.stride}")
        logger.info(f"Threshold: percentile={self.threshold_percentile}, multiplier={self.threshold_multiplier}")
        logger.info(f"Adaptive threshold: {self.use_adaptive_threshold}, Pattern classification: {self.enable_pattern_classification}")
    
    def _validate_config(self) -> None:
        """Validate configuration parameters."""
        if self.window_size <= 0:
            raise ValueError(f"Window size must be positive, got {self.window_size}")
        if self.stride <= 0:
            raise ValueError(f"Stride must be positive, got {self.stride}")
        if not 0 < self.threshold_percentile < 100:
            raise ValueError(f"Threshold percentile must be between 0 and 100, got {self.threshold_percentile}")
        if self.threshold_multiplier <= 0:
            raise ValueError(f"Threshold multiplier must be positive, got {self.threshold_multiplier}")
    
    def _validate_input_data(self, features: np.ndarray, labels: np.ndarray, 
                            allow_empty_classes: bool = False) -> None:
        """
        Validate input data for consistency.
        
        Args:
            features: Feature matrix of shape (n_samples, n_features)
            labels: Label array of shape (n_samples,)
            allow_empty_classes: If True, allow classes with no samples
            
        Raises:
            ValueError: If validation fails
        """
        if not isinstance(features, np.ndarray) or not isinstance(labels, np.ndarray):
            raise TypeError("Features and labels must be numpy arrays")
        
        if features.ndim != 2:
            raise ValueError(f"Features must be 2D array, got shape {features.shape}")
        
        if labels.ndim != 1:
            raise ValueError(f"Labels must be 1D array, got shape {labels.shape}")
        
        if len(features) != len(labels):
            raise ValueError(f"Features length ({len(features)}) != labels length ({len(labels)})")
        
        if len(features) == 0:
            raise ValueError("Empty input data")
        
        if len(features) < self.window_size:
            raise ValueError(f"Input length ({len(features)}) < window size ({self.window_size})")
        
        # Check for NaN or Inf values
        if np.any(np.isnan(features)) or np.any(np.isinf(features)):
            raise ValueError("Features contain NaN or Inf values")
        
        # Check label range if n_classes is known
        if self.n_classes is not None:
            unique_labels = np.unique(labels)
            invalid_labels = unique_labels[unique_labels >= self.n_classes]
            if len(invalid_labels) > 0:
                raise ValueError(f"Labels contain values >= n_classes: {invalid_labels}")
    
    # =========================================================
    # OFFLINE PHASE
    # =========================================================
    
    def estimate_baseline(self, features: np.ndarray, labels: np.ndarray, 
                         n_classes: int = 10) -> None:
        """
        Estimate baseline statistics (offline phase).
        
        Computes per-label centroids and drift threshold from reference data.
        
        Args:
            features: Reference feature matrix of shape (n_samples, n_features)
            labels: Reference labels of shape (n_samples,)
            n_classes: Number of classes in the dataset
        """
        self.n_classes = n_classes
        self.feature_dim = features.shape[1]
        
        # Validate input
        self._validate_input_data(features, labels, allow_empty_classes=True)
        
        if DRIFTLENS_AVAILABLE and self.driftlens is not None:
            try:
                self.driftlens.estimate_baseline(
                    X_ref=features,
                    y_ref=labels,
                    n_classes=n_classes
                )
                logger.info("Real DriftLens baseline estimation successful")
                return
            except Exception as e:
                logger.warning(f"Real DriftLens baseline estimation failed: {e}. Using custom implementation.")
        
        logger.info("Using enhanced custom baseline estimation")
        
        # Compute baseline centroids
        self.baseline_centroids = self._compute_centroids(features, labels)
        
        # Compute baseline statistics
        self.baseline_stats = self._compute_baseline_statistics(features, labels)
        
        # Precompute threshold
        self.threshold = self._compute_enhanced_threshold(features, labels)
        
        # Initialize pattern templates if enabled
        if self.enable_pattern_classification:
            self._initialize_pattern_templates()
        
        logger.info(f"Baseline ready. Threshold = {self.threshold:.4f}")
        logger.info(f"Baseline distribution: mean={self.baseline_stats['mean']:.4f}, "
                   f"std={self.baseline_stats['std']:.4f}")
        logger.info(f"Baseline centroids shape: {self.baseline_centroids.shape}")
    
    def _compute_baseline_statistics(self, features: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """
        Compute comprehensive baseline statistics.
        
        Args:
            features: Reference features
            labels: Reference labels
            
        Returns:
            Dictionary of baseline statistics
        """
        stats_dict = {}
        
        # Self-comparison to estimate natural variation
        scores = []
        n_samples = min(200, len(features) - self.window_size)
        
        for _ in range(n_samples):
            start = np.random.randint(0, len(features) - self.window_size)
            window_X = features[start:start + self.window_size]
            window_y = labels[start:start + self.window_size]
            
            window_centroids = self._compute_centroids(window_X, window_y)
            distances = self._compute_distances_multimetric(
                self.baseline_centroids,
                window_centroids
            )
            scores.append(np.mean(distances['combined']))
        
        scores = np.array(scores)
        stats_dict['mean'] = float(np.mean(scores))
        stats_dict['std'] = float(np.std(scores))
        stats_dict['min'] = float(np.min(scores))
        stats_dict['max'] = float(np.max(scores))
        stats_dict['p95'] = float(np.percentile(scores, 95))
        stats_dict['p99'] = float(np.percentile(scores, 99))
        stats_dict['median'] = float(np.median(scores))
        stats_dict['iqr'] = float(np.percentile(scores, 75) - np.percentile(scores, 25))
        
        return stats_dict
    
    def _compute_enhanced_threshold(self, features: np.ndarray, labels: np.ndarray) -> float:
        """
        Compute enhanced threshold using multiple methods.
        
        Args:
            features: Reference features
            labels: Reference labels
            
        Returns:
            Threshold value
        """
        # Ensure we have enough samples
        max_start = len(features) - self.window_size
        if max_start <= 0:
            raise ValueError(f"Not enough samples for threshold computation")
        
        # Method 1: Percentile-based threshold
        n_samples = min(200, max_start)
        scores = np.zeros(n_samples)
        
        for i in range(n_samples):
            start = np.random.randint(0, max_start)
            sample_X = features[start:start + self.window_size]
            sample_y = labels[start:start + self.window_size]
            
            sample_centroids = self._compute_centroids(sample_X, sample_y)
            distances = self._compute_distances_multimetric(
                self.baseline_centroids,
                sample_centroids
            )
            
            valid_distances = distances['combined'][~np.isnan(distances['combined'])]
            scores[i] = np.mean(valid_distances) if len(valid_distances) > 0 else 0.0
        
        percentile_threshold = float(np.percentile(scores, self.threshold_percentile))
        
        # Method 2: Statistical threshold - MUCH MORE CONSERVATIVE
        statistical_threshold = self.baseline_stats['mean'] + self.threshold_multiplier * self.baseline_stats['std']
        
        # Method 3: IQR-based threshold - MORE CONSERVATIVE
        iqr_threshold = self.baseline_stats['median'] + 5.0 * self.baseline_stats['iqr']
        
        # Method 4: Max-based threshold with higher margin
        max_threshold = self.baseline_stats['max'] * 2.5
        
        # Method 5: Minimum threshold based on p99
        min_threshold = self.baseline_stats['p99'] * 1.2
        
        if self.use_adaptive_threshold:
            # Use weighted combination with higher weight on statistical
            final_threshold = max(
                min_threshold,
                0.1 * percentile_threshold +
                0.6 * statistical_threshold +
                0.2 * iqr_threshold +
                0.1 * max_threshold
            )
        else:
            final_threshold = max(percentile_threshold, min_threshold)
        
        logger.debug(f"Threshold components: percentile={percentile_threshold:.4f}, "
                    f"statistical={statistical_threshold:.4f}, iqr={iqr_threshold:.4f}, "
                    f"max={max_threshold:.4f}, min={min_threshold:.4f}, final={final_threshold:.4f}")
        
        return final_threshold
    
    # =========================================================
    # ONLINE PHASE
    # =========================================================
    
    def detect_drift_online(self, new_features: np.ndarray, new_labels: np.ndarray,
                           timestamps: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Detect drift in streaming data with pattern classification.
        
        Args:
            new_features: New feature matrix of shape (n_samples, n_features)
            new_labels: New labels of shape (n_samples,)
            timestamps: Optional timestamps for each sample
            
        Returns:
            Dictionary containing drift scores, per-label distances, and pattern info
        """
        # Validate state
        if self.baseline_centroids is None or self.threshold is None:
            raise RuntimeError("Baseline must be estimated before online detection")
        
        # Validate input
        self._validate_input_data(new_features, new_labels, allow_empty_classes=True)
        
        if new_features.shape[1] != self.feature_dim:
            raise ValueError(f"Feature dimension mismatch: expected {self.feature_dim}, got {new_features.shape[1]}")
        
        # Create timestamps if not provided
        if timestamps is None:
            timestamps = np.arange(len(new_features))
        else:
            timestamps = np.asarray(timestamps)
            if len(timestamps) != len(new_features):
                raise ValueError(f"Timestamps length ({len(timestamps)}) != features length ({len(new_features)})")
        
        # Use real DriftLens if available
        if DRIFTLENS_AVAILABLE and self.driftlens is not None:
            try:
                return self._detect_with_realdriftlens(new_features, new_labels, timestamps)
            except Exception as e:
                logger.warning(f"Real DriftLens detection failed: {e}. Falling back to custom implementation.")
        
        # Use enhanced custom implementation
        return self._detect_custom_enhanced(new_features, new_labels, timestamps)
    
    def _detect_with_realdriftlens(self, features: np.ndarray, labels: np.ndarray,
                                   timestamps: np.ndarray) -> Dict[str, Any]:
        """
        Detect drift using real DriftLens implementation.
        """
        results = self.driftlens.detect_drift(
            X_new=features,
            y_new=labels,
            timestamps=timestamps
        )
        return results
    
    def _detect_custom_enhanced(self, features: np.ndarray, labels: np.ndarray,
                               timestamps: np.ndarray) -> Dict[str, Any]:
        """
        Detect drift using enhanced custom implementation with pattern classification.
        """
        # Pre-allocate results list
        n_windows = max(0, (len(features) - self.window_size) // self.stride + 1)
        all_scores = [None] * n_windows
        
        # Initialize per-label storage
        per_label_distances = {i: [] for i in range(self.n_classes)}
        
        # Store all window scores for pattern analysis
        window_scores = []
        window_timestamps = []
        
        # Process windows
        for idx, i in enumerate(range(0, len(features) - self.window_size + 1, self.stride)):
            # Extract window data
            window_X = features[i:i + self.window_size]
            window_y = labels[i:i + self.window_size]
            time = timestamps[i + self.window_size // 2]
            
            # Compute centroids for current window
            window_centroids = self._compute_centroids(window_X, window_y)
            
            # Compute multiple distance metrics
            distances = self._compute_distances_multimetric(
                self.baseline_centroids,
                window_centroids
            )
            
            # Compute global scores
            global_score_cosine = float(np.mean(distances['cosine'][~np.isnan(distances['cosine'])]))
            global_score_euclidean = float(np.mean(distances['euclidean'][~np.isnan(distances['euclidean'])]))
            global_score_combined = float(np.mean(distances['combined'][~np.isnan(distances['combined'])]))
            
            # Adaptive threshold with higher baseline and minimum floor
            min_acceptable_threshold = self.threshold * 0.8
            
            if self.use_adaptive_threshold and len(self.adaptive_thresholds) > 10:
                recent_scores = [s['global_score'] for s in self.drift_scores[-10:]]
                recent_mean = np.mean(recent_scores)
                recent_std = np.std(recent_scores)
                
                # Use higher multiplier for adaptive threshold
                ema_alpha = 0.2
                adaptive_candidate = recent_mean + 3.0 * recent_std
                
                # Apply EMA smoothing
                if len(self.adaptive_thresholds) > 0:
                    prev_adaptive = self.adaptive_thresholds[-1]
                    adaptive_threshold = ema_alpha * adaptive_candidate + (1 - ema_alpha) * prev_adaptive
                else:
                    adaptive_threshold = adaptive_candidate
                
                # Don't let adaptive threshold go too low
                current_threshold = max(self.threshold, adaptive_threshold, min_acceptable_threshold)
                self.adaptive_thresholds.append(current_threshold)
            else:
                current_threshold = self.threshold
            
            # More conservative drift detection
            is_drift = global_score_combined > current_threshold and global_score_combined > self.baseline_stats['p95']
            
            # Store window data
            window_scores.append(global_score_combined)
            window_timestamps.append(time)
            
            # Store results
            all_scores[idx] = {
                "timestamp": int(time),
                "global_score": global_score_combined,
                "global_score_cosine": global_score_cosine,
                "global_score_euclidean": global_score_euclidean,
                "threshold": float(current_threshold),
                "base_threshold": float(self.threshold),
                "is_drift": bool(is_drift),
                "per_label_cosine": {int(k): float(v) for k, v in enumerate(distances['cosine']) if not np.isnan(v)},
                "per_label_euclidean": {int(k): float(v) for k, v in enumerate(distances['euclidean']) if not np.isnan(v)},
                "per_label_combined": {int(k): float(v) for k, v in enumerate(distances['combined']) if not np.isnan(v)}
            }
            
            # Update per-label distances
            for label, score in enumerate(distances['combined']):
                if not np.isnan(score):
                    per_label_distances[label].append(float(score))
        
        # Filter out None values
        self.drift_scores = [s for s in all_scores if s is not None]
        self.per_label_scores = per_label_distances
        
        # Update drift history
        for score in self.drift_scores:
            self.drift_history.append(score['global_score'])
        
        # Perform pattern classification if enabled and enough windows
        pattern_info = {}
        if self.enable_pattern_classification and len(self.drift_scores) >= self.min_windows_for_pattern:
            pattern_info = self._classify_drift_pattern_enhanced(window_scores, window_timestamps)
            self.pattern_history.append(pattern_info.get('pattern', DriftPattern.UNKNOWN))
            self.pattern_confidence_history.append(pattern_info.get('confidence', 0.0))
        
        return {
            "drift_scores": self.drift_scores,
            "per_label_distances": per_label_distances,
            "pattern_analysis": pattern_info,
            "baseline_stats": self.baseline_stats,
            "threshold": self.threshold,
            "adaptive_thresholds": self.adaptive_thresholds[-10:] if self.adaptive_thresholds else []
        }
    
    # =========================================================
    # ENHANCED DISTANCE COMPUTATION
    # =========================================================
    
    def _compute_distances_multimetric(self, baseline: np.ndarray, window: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Compute multiple distance metrics between centroids.
        
        Args:
            baseline: Baseline centroids of shape (n_classes, n_features)
            window: Window centroids of shape (n_classes, n_features)
            
        Returns:
            Dictionary with different distance metrics
        """
        # Handle cases where centroids are all zeros
        baseline_norm = np.linalg.norm(baseline, axis=1)
        window_norm = np.linalg.norm(window, axis=1)
        
        # Valid mask for cosine distance (both vectors non-zero)
        valid_cosine = (baseline_norm > 1e-10) & (window_norm > 1e-10)
        
        # Initialize result arrays
        cosine_dist = np.full(self.n_classes, np.nan)
        euclidean_dist = np.full(self.n_classes, np.nan)
        combined_dist = np.full(self.n_classes, np.nan)
        
        # Compute cosine distance for valid pairs
        if np.any(valid_cosine):
            dot_product = np.sum(baseline[valid_cosine] * window[valid_cosine], axis=1)
            similarity = dot_product / (baseline_norm[valid_cosine] * window_norm[valid_cosine])
            # Clip to avoid numerical issues
            similarity = np.clip(similarity, -1.0, 1.0)
            cosine_dist[valid_cosine] = 1 - similarity
        
        # Compute euclidean distance for all pairs
        euclidean_raw = np.linalg.norm(baseline - window, axis=1)
        max_dist = np.sqrt(2 * self.feature_dim)
        euclidean_normalized = euclidean_raw / max_dist
        euclidean_dist = np.clip(euclidean_normalized, 0, 1)
        
        # Compute combined distance with balanced weights
        valid_combined = ~np.isnan(cosine_dist) & (euclidean_dist <= 1.0)
        
        if np.any(valid_combined):
            # Use balanced weights
            cosine_weight = 0.5
            euclidean_weight = 0.5
            
            combined_dist[valid_combined] = (
                cosine_weight * cosine_dist[valid_combined] + 
                euclidean_weight * euclidean_dist[valid_combined]
            )
        
        return {
            'cosine': cosine_dist,
            'euclidean': euclidean_dist,
            'combined': combined_dist
        }
    
    def _compute_centroids(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Compute per-class centroids efficiently.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
            y: Label array of shape (n_samples,)
            
        Returns:
            Centroids matrix of shape (n_classes, n_features)
        """
        centroids = np.zeros((self.n_classes, X.shape[1]), dtype=X.dtype)
        
        # Compute centroids for each class
        for label in range(self.n_classes):
            mask = (y == label)
            if np.sum(mask) > 0:
                centroids[label] = X[mask].mean(axis=0)
        
        return centroids
    
    # =========================================================
    # ENHANCED PATTERN CLASSIFICATION
    # =========================================================
    
    def _initialize_pattern_templates(self) -> None:
        """Initialize templates for different drift patterns with realistic values."""
        self.pattern_templates = {
            DriftPattern.CLEAN: PatternFeatures(
                mean=0.05,
                std=0.01,
                cv=0.2,
                slope=0.0,
                slope_pvalue=0.5,
                r_squared=0.0,
                change_points=0,
                change_point_magnitude=0.0,
                periodicity=0.1,
                dominant_freq=0.0,
                autocorr_lag1=0.8,
                autocorr_lag5=0.6,
                partial_autocorr=0.7,
                skewness=0.0,
                kurtosis=0.0,
                entropy=1.5,
                hurst_exponent=0.5,
                zero_crossing_rate=0.02,
                peak_count=1,
                valley_count=1,
                rising_edges=0,
                falling_edges=0
            ),
            DriftPattern.SUDDEN: PatternFeatures(
                mean=0.30,
                std=0.15,
                cv=0.5,
                slope=0.0,
                slope_pvalue=0.5,
                r_squared=0.0,
                change_points=1,
                change_point_magnitude=0.25,
                periodicity=0.1,
                dominant_freq=0.0,
                autocorr_lag1=0.3,
                autocorr_lag5=0.2,
                partial_autocorr=0.2,
                skewness=1.0,
                kurtosis=1.0,
                entropy=3.0,
                hurst_exponent=0.3,
                zero_crossing_rate=0.1,
                peak_count=2,
                valley_count=1,
                rising_edges=1,
                falling_edges=0
            ),
            DriftPattern.INCREMENTAL: PatternFeatures(
                mean=0.25,
                std=0.10,
                cv=0.4,
                slope=0.002,
                slope_pvalue=0.01,
                r_squared=0.7,
                change_points=0,
                change_point_magnitude=0.0,
                periodicity=0.1,
                dominant_freq=0.0,
                autocorr_lag1=0.7,
                autocorr_lag5=0.5,
                partial_autocorr=0.5,
                skewness=0.2,
                kurtosis=-0.3,
                entropy=2.5,
                hurst_exponent=0.7,
                zero_crossing_rate=0.05,
                peak_count=1,
                valley_count=1,
                rising_edges=5,
                falling_edges=0
            ),
            DriftPattern.PERIODIC: PatternFeatures(
                mean=0.25,
                std=0.20,
                cv=0.8,
                slope=0.0,
                slope_pvalue=0.5,
                r_squared=0.0,
                change_points=2,
                change_point_magnitude=0.15,
                periodicity=0.8,
                dominant_freq=0.05,
                autocorr_lag1=0.4,
                autocorr_lag5=0.3,
                partial_autocorr=0.3,
                skewness=0.0,
                kurtosis=-1.2,
                entropy=3.5,
                hurst_exponent=0.4,
                zero_crossing_rate=0.2,
                peak_count=5,
                valley_count=5,
                rising_edges=10,
                falling_edges=10
            ),
            DriftPattern.RECURRENT: PatternFeatures(
                mean=0.25,
                std=0.18,
                cv=0.72,
                slope=0.0,
                slope_pvalue=0.5,
                r_squared=0.0,
                change_points=2,
                change_point_magnitude=0.2,
                periodicity=0.6,
                dominant_freq=0.02,
                autocorr_lag1=0.5,
                autocorr_lag5=0.4,
                partial_autocorr=0.4,
                skewness=0.1,
                kurtosis=-0.9,
                entropy=3.2,
                hurst_exponent=0.45,
                zero_crossing_rate=0.15,
                peak_count=3,
                valley_count=3,
                rising_edges=5,
                falling_edges=5
            )
        }
    
    def _extract_pattern_features_enhanced(self, scores: List[float], timestamps: List[int]) -> PatternFeatures:
        """
        Extract comprehensive features from drift score sequence for pattern classification.
        
        Args:
            scores: List of drift scores
            timestamps: List of timestamps
            
        Returns:
            PatternFeatures object with extracted features
        """
        scores_array = np.array(scores)
        n = len(scores_array)
        
        if n < 10:
            return PatternFeatures()
        
        features = PatternFeatures()
        
        # Basic statistics
        features.mean = float(np.mean(scores_array))
        features.std = float(np.std(scores_array))
        features.cv = float(features.std / (features.mean + 1e-8))
        
        # Trend analysis
        if n > 2:
            x = np.arange(n)
            slope, intercept, r_value, p_value, std_err = stats.linregress(x, scores_array)
            features.slope = float(slope)
            features.slope_pvalue = float(p_value)
            features.r_squared = float(r_value ** 2)
        
        # Change point detection
        if n > 20:
            window = min(10, n // 10)
            rolling_mean = np.array([np.mean(scores_array[max(0, i-window):i+1]) for i in range(n)])
            rolling_std = np.array([np.std(scores_array[max(0, i-window):i+1]) for i in range(n)])
            
            changes = np.where(np.abs(np.diff(rolling_mean)) > 3.0 * np.mean(rolling_std[1:]))[0]
            features.change_points = int(len(changes))
            
            if len(changes) > 0:
                features.change_point_magnitude = float(np.mean(np.abs(np.diff(rolling_mean)[changes])))
        
        # Periodicity analysis
        if n > 30:
            fft = np.fft.fft(scores_array - features.mean)
            power = np.abs(fft)[:n//2]
            
            if len(power) > 2:
                power_normalized = power / (np.max(power) + 1e-8)
                peak_indices = signal.find_peaks(power_normalized, height=0.2, distance=3)[0]
                
                if len(peak_indices) > 0:
                    features.periodicity = float(np.max(power_normalized[peak_indices]))
                    features.dominant_freq = float(peak_indices[0] / n) if peak_indices[0] > 0 else 0.0
            
            # Autocorrelation
            autocorr = np.correlate(scores_array - features.mean, scores_array - features.mean, mode='full')
            autocorr = autocorr[n-1:] / (autocorr[n-1] + 1e-8)
            
            if len(autocorr) > 5:
                features.autocorr_lag1 = float(autocorr[1]) if len(autocorr) > 1 else 0.0
                features.autocorr_lag5 = float(autocorr[5]) if len(autocorr) > 5 else 0.0
            
            if n > 10:
                features.partial_autocorr = float(autocorr[1])
        
        # Distribution shape
        if n > 5:
            features.skewness = float(stats.skew(scores_array))
            features.kurtosis = float(stats.kurtosis(scores_array))
            
            hist, _ = np.histogram(scores_array, bins=min(20, n//2))
            hist = hist / (np.sum(hist) + 1e-8)
            features.entropy = float(-np.sum(hist * np.log(hist + 1e-8)))
        
        # Hurst exponent
        if n > 50:
            try:
                features.hurst_exponent = self._compute_hurst_exponent(scores_array)
            except:
                features.hurst_exponent = 0.5
        
        # Zero crossing rate
        centered = scores_array - np.mean(scores_array)
        zero_crossings = np.where(np.diff(np.signbit(centered)))[0]
        features.zero_crossing_rate = float(len(zero_crossings) / n)
        
        # Peak and valley detection
        if n > 10:
            peaks = signal.find_peaks(scores_array, distance=5)[0]
            features.peak_count = int(len(peaks))
            
            valleys = signal.find_peaks(-scores_array, distance=5)[0]
            features.valley_count = int(len(valleys))
            
            diff_scores = np.diff(scores_array)
            features.rising_edges = int(np.sum(diff_scores > 0.05))
            features.falling_edges = int(np.sum(diff_scores < -0.05))
        
        return features
    
    def _compute_hurst_exponent(self, ts: np.ndarray) -> float:
        """Compute Hurst exponent for time series."""
        lags = range(2, min(20, len(ts)//2))
        tau = [np.std(np.subtract(ts[lag:], ts[:-lag])) for lag in lags]
        
        tau = [t for t in tau if t > 0 and not np.isnan(t)]
        
        if len(tau) < 2:
            return 0.5
        
        m = np.polyfit(np.log(lags[:len(tau)]), np.log(tau), 1)
        hurst = m[0]
        
        return float(np.clip(hurst, 0, 1))
    
    def _classify_drift_pattern_enhanced(self, scores: List[float], timestamps: List[int]) -> Dict[str, Any]:
        """
        Enhanced drift pattern classification using multiple methods.
        
        Args:
            scores: List of drift scores
            timestamps: List of timestamps
            
        Returns:
            Dictionary with pattern classification results
        """
        features = self._extract_pattern_features_enhanced(scores, timestamps)
        
        # Template matching
        template_similarities = {}
        for pattern, template in self.pattern_templates.items():
            similarity = self._calculate_pattern_similarity_enhanced(features, template)
            template_similarities[pattern] = similarity
        
        # Rule-based classification
        rule_based_pattern = self._rule_based_classification(features, scores)
        rule_based_confidence = 0.7 if rule_based_pattern != DriftPattern.UNKNOWN else 0.3
        
        # ML-based classification
        ml_pattern = DriftPattern.UNKNOWN
        ml_confidence = 0.0
        
        if self.is_classifier_trained and self.pattern_classifier is not None:
            try:
                feature_array = features.to_array().reshape(1, -1)
                feature_scaled = self.feature_scaler.transform(feature_array)
                
                proba = self.pattern_classifier.predict_proba(feature_scaled)[0]
                pred_idx = np.argmax(proba)
                ml_confidence = float(proba[pred_idx])
                
                classes = self.pattern_classifier.classes_
                if pred_idx < len(classes):
                    ml_pattern = classes[pred_idx]
            except Exception as e:
                logger.debug(f"ML classification failed: {e}")
        
        # Ensemble decision
        weights = {
            'template': 0.4,
            'rule': 0.4,
            'ml': 0.2 if self.is_classifier_trained else 0.0
        }
        
        if not self.is_classifier_trained:
            weights['template'] = 0.5
            weights['rule'] = 0.5
        
        pattern_votes = {}
        for pattern in DriftPattern.__dict__.values():
            if isinstance(pattern, str) and not pattern.startswith('_'):
                pattern_votes[pattern] = 0.0
        
        for pattern, similarity in template_similarities.items():
            pattern_votes[pattern] += weights['template'] * similarity
        
        pattern_votes[rule_based_pattern] += weights['rule'] * rule_based_confidence
        
        if ml_pattern in pattern_votes:
            pattern_votes[ml_pattern] += weights['ml'] * ml_confidence
        
        best_pattern = max(pattern_votes, key=pattern_votes.get)
        confidence = pattern_votes[best_pattern]
        
        # Validation
        if best_pattern == DriftPattern.CLEAN and features.mean > self.threshold * 0.6:
            second_best = sorted(pattern_votes.items(), key=lambda x: x[1], reverse=True)[1]
            if second_best[1] > 0.3:
                best_pattern = second_best[0]
                confidence = second_best[1]
        
        if confidence < 0.4:
            best_pattern = DriftPattern.MIXED
            confidence = 0.3
        
        return {
            'pattern': best_pattern,
            'confidence': float(confidence),
            'has_drift': best_pattern != DriftPattern.CLEAN,
            'features': features.to_dict(),
            'template_similarities': template_similarities,
            'rule_based': rule_based_pattern,
            'ml_prediction': ml_pattern if ml_pattern != DriftPattern.UNKNOWN else None
        }
    
    def _rule_based_classification(self, features: PatternFeatures, scores: List[float]) -> str:
        """
        Rule-based pattern classification as fallback.
        
        Args:
            features: Extracted pattern features
            scores: Raw drift scores
            
        Returns:
            Predicted pattern
        """
        scores_array = np.array(scores)
        n = len(scores_array)
        
        # Rule 1: Clean
        if features.mean < 0.10 and features.std < 0.03 and abs(features.slope) < 0.0005:
            return DriftPattern.CLEAN
        
        # Rule 2: Sudden
        if features.change_points >= 1 and features.change_point_magnitude > 0.2 and features.std > 0.08:
            if n > 20:
                change_idx = np.argmax(np.abs(np.diff(scores_array)))
                if change_idx > n // 3 and change_idx < 2 * n // 3:
                    pre_change = np.mean(scores_array[:change_idx])
                    post_change = np.mean(scores_array[change_idx:])
                    if post_change - pre_change > 0.15:
                        return DriftPattern.SUDDEN
        
        # Rule 3: Incremental
        if features.slope > 0.001 and features.slope_pvalue < 0.05 and features.r_squared > 0.5:
            if features.change_points <= 1:
                return DriftPattern.INCREMENTAL
        
        # Rule 4: Periodic
        if features.periodicity > 0.4 and features.peak_count > 3 and features.valley_count > 3:
            if features.autocorr_lag1 < 0.6 and features.zero_crossing_rate > 0.1:
                return DriftPattern.PERIODIC
        
        # Rule 5: Recurrent
        if features.change_points >= 2 and 0.2 < features.periodicity < 0.7:
            if features.peak_count >= 2 and features.valley_count >= 2:
                return DriftPattern.RECURRENT
        
        return DriftPattern.UNKNOWN
    
    def _calculate_pattern_similarity_enhanced(self, features: PatternFeatures, template: PatternFeatures) -> float:
        """
        Enhanced similarity calculation between features and template.
        
        Args:
            features: Extracted features
            template: Pattern template
            
        Returns:
            Similarity score between 0 and 1
        """
        feature_fields = [f for f in dir(features) if not f.startswith('_') and not callable(getattr(features, f))]
        
        similarities = []
        weights = {
            'mean': 0.15,
            'std': 0.12,
            'cv': 0.05,
            'slope': 0.12,
            'r_squared': 0.05,
            'change_points': 0.10,
            'change_point_magnitude': 0.05,
            'periodicity': 0.10,
            'autocorr_lag1': 0.06,
            'autocorr_lag5': 0.03,
            'skewness': 0.03,
            'kurtosis': 0.02,
            'entropy': 0.04,
            'hurst_exponent': 0.03,
            'zero_crossing_rate': 0.03,
            'peak_count': 0.02
        }
        
        for field in feature_fields:
            if field not in weights:
                continue
            
            f_val = getattr(features, field)
            t_val = getattr(template, field)
            
            if field in ['change_points', 'peak_count', 'valley_count', 'rising_edges', 'falling_edges']:
                if t_val == 0:
                    sim = 1.0 if abs(f_val - t_val) < 2 else 0.5
                else:
                    ratio = min(f_val, t_val) / (max(f_val, t_val) + 1e-8)
                    sim = ratio
            else:
                if field in ['mean', 'std', 'cv']:
                    scale = max(abs(t_val) * 0.5, 0.02)
                elif field in ['slope', 'autocorr_lag1', 'autocorr_lag5']:
                    scale = max(abs(t_val) * 0.3, 0.02)
                elif field in ['periodicity', 'r_squared']:
                    scale = 0.2
                elif field in ['entropy', 'hurst_exponent']:
                    scale = 0.3
                else:
                    scale = max(abs(t_val) * 0.2, 0.02)
                
                diff = abs(f_val - t_val)
                sim = np.exp(-diff / scale)
            
            similarities.append(sim * weights[field])
        
        return float(np.sum(similarities)) / (sum(weights.values()) + 1e-8)
    
    def train_pattern_classifier(self, features_list: List[np.ndarray], labels_list: List[str]) -> None:
        """
        Train a random forest classifier for pattern recognition.
        
        Args:
            features_list: List of feature arrays
            labels_list: List of corresponding pattern labels
        """
        if len(features_list) < 10:
            logger.warning(f"Not enough samples for training: {len(features_list)}")
            return
        
        X = np.array(features_list)
        y = np.array(labels_list)
        
        X_scaled = self.feature_scaler.fit_transform(X)
        
        self.pattern_classifier = RandomForestClassifier(
            n_estimators=50,
            max_depth=10,
            random_state=42
        )
        
        self.pattern_classifier.fit(X_scaled, y)
        self.is_classifier_trained = True
        
        logger.info(f"Pattern classifier trained on {len(features_list)} samples")
    
    def add_training_sample(self, features: PatternFeatures, pattern: str) -> None:
        """
        Add a training sample for the pattern classifier.
        
        Args:
            features: Extracted pattern features
            pattern: True pattern label
        """
        self.training_features.append(features.to_array())
        self.training_labels.append(pattern)
        
        if len(self.training_features) >= 20 and not self.is_classifier_trained:
            self.train_pattern_classifier(self.training_features, self.training_labels)
    
    # =========================================================
    # SUMMARY AND UTILITIES
    # =========================================================
    
    def get_drift_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive summary statistics of drift detection results.
        
        Returns:
            Dictionary with summary statistics
        """
        if not self.drift_scores:
            return {
                "status": "No drift scores available",
                "mean_drift_score": 0.0,
                "max_drift_score": 0.0,
                "min_drift_score": 0.0,
                "drift_frequency": 0.0,
                "n_drift_events": 0,
                "total_windows": 0
            }
        
        scores = np.array([s["global_score"] for s in self.drift_scores])
        flags = np.array([s["is_drift"] for s in self.drift_scores])
        
        drift_events = np.where(flags)[0]
        drift_durations = []
        
        if len(drift_events) > 0:
            current_duration = 1
            for i in range(1, len(drift_events)):
                if drift_events[i] == drift_events[i-1] + 1:
                    current_duration += 1
                else:
                    drift_durations.append(current_duration)
                    current_duration = 1
            drift_durations.append(current_duration)
        
        first_drift_idx = np.argmax(flags) if np.any(flags) else -1
        
        summary = {
            "status": "success",
            "mean_drift_score": float(scores.mean()),
            "median_drift_score": float(np.median(scores)),
            "max_drift_score": float(scores.max()),
            "min_drift_score": float(scores.min()),
            "std_drift_score": float(scores.std()),
            "drift_frequency": float(flags.mean()),
            "n_drift_events": int(flags.sum()),
            "total_windows": int(len(scores)),
            "threshold": float(self.threshold) if self.threshold else None,
            "first_drift_at_window": int(first_drift_idx) if first_drift_idx >= 0 else -1,
            "drift_durations": {
                "mean": float(np.mean(drift_durations)) if drift_durations else 0,
                "max": int(np.max(drift_durations)) if drift_durations else 0,
                "min": int(np.min(drift_durations)) if drift_durations else 0
            },
            "baseline_stats": self.baseline_stats
        }
        
        if self.pattern_history:
            pattern_counts = {}
            pattern_confidences = {}
            
            for i, pattern in enumerate(self.pattern_history):
                pattern_counts[pattern] = pattern_counts.get(pattern, 0) + 1
                if i < len(self.pattern_confidence_history):
                    if pattern not in pattern_confidences:
                        pattern_confidences[pattern] = []
                    pattern_confidences[pattern].append(self.pattern_confidence_history[i])
            
            total_patterns = len(self.pattern_history)
            summary["pattern_distribution"] = {
                pattern: {
                    "frequency": count / total_patterns,
                    "avg_confidence": float(np.mean(pattern_confidences[pattern])) if pattern in pattern_confidences else 0.0
                }
                for pattern, count in pattern_counts.items()
            }
            
            if pattern_counts:
                summary["dominant_pattern"] = max(pattern_counts, key=pattern_counts.get)
        
        return summary
    
    def get_class_drift_summary(self) -> Dict[int, Dict[str, float]]:
        """
        Get per-class drift statistics.
        
        Returns:
            Dictionary mapping class indices to drift statistics
        """
        summary = {}
        
        for class_idx, distances in self.per_label_scores.items():
            if distances:
                dist_array = np.array(distances)
                summary[class_idx] = {
                    "mean_distance": float(dist_array.mean()),
                    "median_distance": float(np.median(dist_array)),
                    "max_distance": float(dist_array.max()),
                    "min_distance": float(dist_array.min()),
                    "std_distance": float(dist_array.std()),
                    "p95_distance": float(np.percentile(dist_array, 95)),
                    "n_measurements": len(distances)
                }
            else:
                summary[class_idx] = {
                    "mean_distance": 0.0,
                    "median_distance": 0.0,
                    "max_distance": 0.0,
                    "min_distance": 0.0,
                    "std_distance": 0.0,
                    "p95_distance": 0.0,
                    "n_measurements": 0,
                    "note": "No measurements for this class"
                }
        
        return summary
    
    def get_most_affected_classes(self, top_k: int = 5) -> List[Tuple[int, float]]:
        """
        Get the classes most affected by drift.
        
        Args:
            top_k: Number of top classes to return
            
        Returns:
            List of (class_idx, drift_distance) tuples
        """
        class_means = {}
        for class_idx, distances in self.per_label_scores.items():
            if distances:
                class_means[class_idx] = float(np.mean(distances))
        
        sorted_classes = sorted(class_means.items(), key=lambda x: x[1], reverse=True)
        return sorted_classes[:top_k]
    
    def export_results(self, filepath: str) -> None:
        """
        Export drift detection results to JSON file.
        
        Args:
            filepath: Path to save results
        """
        results = {
            "summary": self.get_drift_summary(),
            "class_summary": self.get_class_drift_summary(),
            "most_affected": self.get_most_affected_classes(),
            "threshold": float(self.threshold) if self.threshold else None,
            "baseline_stats": self.baseline_stats,
            "config": self.config,
            "pattern_history": self.pattern_history[-100:] if self.pattern_history else [],
            "pattern_confidence": [float(c) for c in self.pattern_confidence_history[-100:]] if self.pattern_confidence_history else []
        }
        
        if self.drift_scores:
            sample_rate = max(1, len(self.drift_scores) // 100)
            results["drift_scores_sample"] = [
                {
                    "timestamp": s["timestamp"],
                    "global_score": s["global_score"],
                    "is_drift": s["is_drift"]
                }
                for i, s in enumerate(self.drift_scores) if i % sample_rate == 0
            ]
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Results exported to {filepath}")
    
    def reset(self) -> None:
        """Reset drift scores while keeping baseline statistics."""
        self.drift_scores = []
        self.per_label_scores = {}
        self.drift_history.clear()
        self.pattern_history = []
        self.pattern_confidence_history = []
        self.adaptive_thresholds = []
        logger.info("Drift scores reset")