# # analysis/drift_patterns.py
# """
# Analysis of drift patterns and characterization.
# """

# import numpy as np
# from typing import Dict, List, Tuple
# from scipy import stats
# from scipy.signal import find_peaks, detrend  # FIXED: Added detrend here
# import logging

# logger = logging.getLogger(__name__)

# class DriftPatternAnalyzer:
#     """
#     Analyze and characterize detected drift patterns.
#     """
    
#     def __init__(self, config: dict):
#         self.config = config
        
#     def characterize_drift_type(self, 
#                                drift_scores: List[Dict],
#                                window_size: int = 10) -> Dict:
#         """
#         Characterize the type of drift based on score pattern.
        
#         Returns:
#             Dictionary with drift type classification and metrics
#         """
#         scores = np.array([s['global_score'] for s in drift_scores])
#         timestamps = np.array([s['timestamp'] for s in drift_scores])
        
#         if len(scores) < window_size:
#             return {'type': 'insufficient_data'}
        
#         # Calculate rolling statistics
#         rolling_mean = np.convolve(scores, np.ones(window_size)/window_size, mode='valid')
#         rolling_std = np.array([np.std(scores[i:i+window_size]) 
#                                for i in range(len(scores)-window_size+1)])
        
#         # Detect sudden changes (spikes)
#         sudden_score = self._detect_sudden_drift(scores, rolling_mean, rolling_std)
        
#         # Detect gradual trends
#         trend_score = self._detect_gradual_drift(scores, timestamps)
        
#         # Detect periodic patterns
#         periodic_score = self._detect_periodic_drift(scores)
        
#         # Classify based on highest score
#         scores_dict = {
#             'sudden': sudden_score,
#             'incremental': trend_score,
#             'periodic': periodic_score
#         }
        
#         drift_type = max(scores_dict, key=scores_dict.get)
        
#         return {
#             'type': drift_type,
#             'confidence_scores': scores_dict,
#             'sudden_metrics': self._get_sudden_metrics(scores, rolling_mean) if sudden_score > 0.5 else None,
#             'trend_metrics': self._get_trend_metrics(scores, timestamps) if trend_score > 0.5 else None,
#             'periodic_metrics': self._get_periodic_metrics(scores) if periodic_score > 0.5 else None
#         }
    
#     def _detect_sudden_drift(self, scores: np.ndarray, 
#                              rolling_mean: np.ndarray,
#                              rolling_std: np.ndarray) -> float:
#         """Detect sudden drift patterns (sharp changes)"""
#         if len(rolling_mean) < 2:
#             return 0.0
        
#         # Calculate rate of change
#         diff = np.diff(rolling_mean)
#         max_change = np.max(np.abs(diff))
        
#         # Look for spikes above threshold
#         threshold = np.mean(scores) + 2 * np.std(scores)
#         spikes = scores[scores > threshold]
        
#         spike_ratio = len(spikes) / len(scores)
#         change_score = min(max_change / (np.std(scores) + 1e-8), 1.0)
        
#         # Combine metrics
#         sudden_score = 0.6 * change_score + 0.4 * spike_ratio
        
#         return sudden_score
    
#     def _detect_gradual_drift(self, scores: np.ndarray, 
#                               timestamps: np.ndarray) -> float:
#         """Detect gradual/incremental drift patterns"""
#         if len(scores) < 10:
#             return 0.0
        
#         # Perform linear regression
#         slope, intercept, r_value, p_value, std_err = stats.linregress(
#             np.arange(len(scores)), scores
#         )
        
#         # R-squared indicates linear trend
#         r_squared = r_value ** 2
        
#         # Check if trend is significant
#         trend_strength = min(abs(slope) * len(scores) / (np.std(scores) + 1e-8), 1.0)
        
#         # Combine metrics
#         gradual_score = 0.7 * r_squared + 0.3 * trend_strength
        
#         return gradual_score
    
#     def _detect_periodic_drift(self, scores: np.ndarray) -> float:
#         """Detect periodic/cyclic drift patterns - FIXED VERSION"""
#         if len(scores) < 50:
#             return 0.0
        
#         # Remove trend for periodicity detection - FIXED: using detrend from scipy.signal
#         detrended = detrend(scores)
        
#         # Perform FFT
#         fft = np.fft.fft(detrended)
#         frequencies = np.fft.fftfreq(len(detrended))
        
#         # Look for dominant frequencies
#         magnitude = np.abs(fft)
#         magnitude[0] = 0  # Ignore DC component
        
#         # Find peaks in frequency domain
#         peaks, properties = find_peaks(magnitude[:len(magnitude)//2], 
#                                        height=np.mean(magnitude))
        
#         if len(peaks) > 0:
#             # Check if there's a clear dominant frequency
#             dominant_peak_idx = np.argmax(magnitude[peaks])
#             peak_height = magnitude[peaks][dominant_peak_idx]
#             mean_height = np.mean(magnitude)
            
#             periodicity_score = min(peak_height / (mean_height + 1e-8) / 3, 1.0)
#         else:
#             periodicity_score = 0.0
        
#         return periodicity_score
    
#     def _get_sudden_metrics(self, scores: np.ndarray, 
#                             rolling_mean: np.ndarray) -> Dict:
#         """Get metrics for sudden drift"""
#         diff = np.diff(rolling_mean)
#         max_change_point = np.argmax(np.abs(diff))
        
#         return {
#             'max_change': float(np.max(np.abs(diff))),
#             'change_point': int(max_change_point),
#             'n_spikes': int(np.sum(scores > np.mean(scores) + 2*np.std(scores)))
#         }
    
#     def _get_trend_metrics(self, scores: np.ndarray, 
#                            timestamps: np.ndarray) -> Dict:
#         """Get metrics for gradual drift"""
#         slope, intercept, r_value, p_value, std_err = stats.linregress(
#             np.arange(len(scores)), scores
#         )
        
#         return {
#             'slope': float(slope),
#             'r_squared': float(r_value ** 2),
#             'p_value': float(p_value),
#             'trend_direction': 'increasing' if slope > 0 else 'decreasing'
#         }
    
#     def _get_periodic_metrics(self, scores: np.ndarray) -> Dict:
#         """Get metrics for periodic drift"""
#         detrended = detrend(scores)
#         fft = np.fft.fft(detrended)
#         frequencies = np.fft.fftfreq(len(detrended))
        
#         magnitude = np.abs(fft)
#         magnitude[0] = 0
        
#         # Find dominant frequency
#         dominant_freq_idx = np.argmax(magnitude[:len(magnitude)//2])
#         dominant_freq = frequencies[dominant_freq_idx]
        
#         period = int(1 / abs(dominant_freq)) if dominant_freq != 0 else None
        
#         return {
#             'dominant_frequency': float(dominant_freq),
#             'period': period,
#             'period_strength': float(magnitude[dominant_freq_idx] / np.mean(magnitude))
#         }





# analysis/drift_patterns_optimized.py
"""
Optimized Drift Pattern Analyzer
Production-ready version focused on:
- Speed
- Robustness
- Small drift detection
- Numerical stability
"""

import numpy as np
from typing import Dict, List
from scipy import stats
from scipy.signal import find_peaks, detrend
from numpy.lib.stride_tricks import sliding_window_view
import logging

logger = logging.getLogger(__name__)


class DriftPatternAnalyzer:

    def __init__(self, config: dict):
        """
        config example:
        {
            "window_size": 10,
            "min_confidence": 0.4,
            "spike_percentile": 95
        }
        """
        self.config = config
        self.window_size = config.get("window_size", 10)
        self.min_confidence = config.get("min_confidence", 0.4)
        self.spike_percentile = config.get("spike_percentile", 95)

    # ============================================================
    # MAIN ENTRY
    # ============================================================

    def characterize_drift_type(self, drift_scores: List[Dict]) -> Dict:

        if len(drift_scores) < self.window_size:
            return {"type": "insufficient_data"}

        # --------------------------------------------------------
        # Extract numeric arrays
        # --------------------------------------------------------
        scores = np.asarray([s["global_score"] for s in drift_scores])
        timestamps = np.asarray([s["timestamp"] for s in drift_scores])

        # Precompute stats (avoid recalculating multiple times)
        mean_score = scores.mean()
        std_score = scores.std() + 1e-8  # avoid division by zero

        # --------------------------------------------------------
        # Rolling window statistics (vectorized)
        # --------------------------------------------------------
        windows = sliding_window_view(scores, self.window_size)
        rolling_mean = windows.mean(axis=1)
        rolling_std = windows.std(axis=1)

        # --------------------------------------------------------
        # Compute pattern scores
        # --------------------------------------------------------
        sudden_score = self._detect_sudden(
            scores, rolling_mean, mean_score, std_score
        )

        gradual_score = self._detect_gradual(scores, std_score)

        periodic_score = self._detect_periodic(scores)

        scores_dict = {
            "sudden": sudden_score,
            "incremental": gradual_score,
            "periodic": periodic_score,
        }

        # --------------------------------------------------------
        # Avoid forced classification
        # --------------------------------------------------------
        best_type = max(scores_dict, key=scores_dict.get)

        if scores_dict[best_type] < self.min_confidence:
            drift_type = "no_clear_pattern"
        else:
            drift_type = best_type

        return {
            "type": drift_type,
            "confidence_scores": scores_dict,
        }

    # ============================================================
    # SUDDEN DRIFT
    # ============================================================

    def _detect_sudden(
        self,
        scores: np.ndarray,
        rolling_mean: np.ndarray,
        mean_score: float,
        std_score: float,
    ) -> float:
        """
        Detect abrupt structural breaks.

        Strategy:
        1. Look at maximum jump in rolling mean
        2. Detect extreme spikes using percentile (robust to skew)
        """

        if len(rolling_mean) < 2:
            return 0.0

        # Structural change
        diff = np.diff(rolling_mean)
        max_jump = np.abs(diff).max()
        structural_score = min(max_jump / std_score, 1.0)

        # Spike detection (robust percentile instead of 2σ)
        threshold = np.percentile(scores, self.spike_percentile)
        spike_ratio = np.sum(scores > threshold) / len(scores)

        return 0.6 * structural_score + 0.4 * spike_ratio

    # ============================================================
    # GRADUAL DRIFT
    # ============================================================

    def _detect_gradual(self, scores: np.ndarray, std_score: float) -> float:
        """
        Detect monotonic trend using robust regression.
        """

        if len(scores) < 10:
            return 0.0

        # Theil-Sen slope (robust to outliers)
        slope, intercept, lower, upper = stats.theilslopes(scores)

        # Kendall tau for monotonicity
        tau, p_value = stats.kendalltau(np.arange(len(scores)), scores)

        trend_strength = min(abs(slope) * len(scores) / std_score, 1.0)
        monotonic_strength = abs(tau)

        return 0.6 * monotonic_strength + 0.4 * trend_strength

    # ============================================================
    # PERIODIC DRIFT
    # ============================================================

    def _detect_periodic(self, scores: np.ndarray) -> float:
        """
        Detect cyclic behavior using Fast Fourier Transform.

        Uses rFFT (real FFT) for speed.
        """

        if len(scores) < 50:
            return 0.0

        detrended = detrend(scores)

        # Faster real FFT
        fft = np.fft.rfft(detrended)
        magnitude = np.abs(fft)
        magnitude[0] = 0  # remove DC component

        mean_mag = magnitude.mean() + 1e-8

        peaks, _ = find_peaks(magnitude, height=mean_mag)

        if len(peaks) == 0:
            return 0.0

        dominant_peak = magnitude[peaks].max()
        return min(dominant_peak / (mean_mag * 3), 1.0)