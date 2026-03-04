# visualization/plots.py
"""
Visualization utilities for drift detection results.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List, Optional
import os

class DriftVisualizer:
    """Create publication-quality visualizations"""
    
    def __init__(self, config: dict):
        self.config = config
        plt.style.use(config['visualization']['style'])
        self.figsize = tuple(config['visualization']['figure_size'])
        self.dpi = config['visualization']['dpi']
        self.output_dir = config['experiment']['output_dir']
        
        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)
        
    def plot_drift_scores(self,
                          timestamps: List,
                          scores: List[float],
                          thresholds: List[float],
                          drift_flags: List[bool],
                          title: str = "Drift Detection Over Time",
                          save: bool = True) -> plt.Figure:
        """Plot global drift scores with threshold"""
        
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        # Plot scores
        ax.plot(timestamps, scores, 'b-', label='Drift Score', linewidth=2)
        ax.plot(timestamps, thresholds, 'r--', label='Threshold', linewidth=2)
        
        # Highlight drift regions
        drift_regions = []
        current_region = []
        for i, flag in enumerate(drift_flags):
            if flag:
                current_region.append(timestamps[i])
            elif current_region:
                drift_regions.append(current_region)
                current_region = []
        
        for region in drift_regions:
            if region:
                ax.axvspan(region[0], region[-1], alpha=0.2, color='red')
        
        ax.set_xlabel('Time')
        ax.set_ylabel('Drift Score')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save:
            plt.savefig(os.path.join(self.output_dir, 'drift_scores.png'), 
                       bbox_inches='tight', dpi=self.dpi)
        
        return fig
    
    def plot_per_label_drift(self,
                            timestamps: List,
                            label_time_series: List[Dict],
                            title: str = "Per-Label Drift Distances",
                            save: bool = True) -> plt.Figure:
        """Plot drift distances for each label"""
        
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        for label_data in label_time_series:
            ax.plot(timestamps[:len(label_data['data'])], 
                   label_data['data'], 
                   label=label_data['name'],
                   linewidth=1.5,
                   alpha=0.7)
        
        ax.set_xlabel('Time')
        ax.set_ylabel('Drift Distance')
        ax.set_title(title)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(self.output_dir, 'per_label_drift.png'), 
                       bbox_inches='tight', dpi=self.dpi)
        
        return fig
    
    def plot_drift_heatmap(self,
                          per_label_distances: Dict[int, List[float]],
                          class_names: Dict[int, str],
                          title: str = "Drift Distance Heatmap",
                          save: bool = True) -> plt.Figure:
        """Create heatmap of per-label drift over time"""
        
        # Convert to matrix
        labels = sorted(per_label_distances.keys())
        max_len = max(len(distances) for distances in per_label_distances.values())
        
        # Pad sequences to same length
        matrix = []
        for label in labels:
            distances = per_label_distances[label]
            padded = distances + [0] * (max_len - len(distances))
            matrix.append(padded)
        
        matrix = np.array(matrix)
        
        fig, ax = plt.subplots(figsize=(12, 6), dpi=self.dpi)
        
        im = ax.imshow(matrix, aspect='auto', cmap='YlOrRd', 
                      interpolation='nearest')
        
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels([class_names[l] for l in labels])
        ax.set_xlabel('Time Window')
        ax.set_title(title)
        
        plt.colorbar(im, ax=ax, label='Drift Distance')
        
        if save:
            plt.savefig(os.path.join(self.output_dir, 'drift_heatmap.png'), 
                       bbox_inches='tight', dpi=self.dpi)
        
        return fig
    
    def plot_drift_pattern_analysis(self,
                                   drift_scores: List[Dict],
                                   pattern_analysis: Dict,
                                   save: bool = True) -> plt.Figure:
        """Plot analysis of drift patterns"""
        
        scores = np.array([s['global_score'] for s in drift_scores])
        timestamps = np.array([s['timestamp'] for s in drift_scores])
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=self.dpi)
        
        # Plot 1: Raw scores with detected pattern
        ax1 = axes[0, 0]
        ax1.plot(timestamps, scores, 'b-', linewidth=2)
        ax1.set_title(f"Detected Pattern: {pattern_analysis['type']}")
        ax1.set_xlabel('Time')
        ax1.set_ylabel('Drift Score')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Rolling statistics
        ax2 = axes[0, 1]
        window = 10
        rolling_mean = np.convolve(scores, np.ones(window)/window, mode='valid')
        rolling_std = np.array([np.std(scores[i:i+window]) 
                               for i in range(len(scores)-window+1)])
        
        ax2.plot(timestamps[window-1:], rolling_mean, 'r-', label='Rolling Mean')
        ax2.fill_between(timestamps[window-1:], 
                         rolling_mean - rolling_std,
                         rolling_mean + rolling_std,
                         alpha=0.2, color='red', label='±1 Std')
        ax2.set_title('Rolling Statistics')
        ax2.set_xlabel('Time')
        ax2.set_ylabel('Score')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Score distribution
        ax3 = axes[1, 0]
        ax3.hist(scores, bins=30, edgecolor='black', alpha=0.7)
        ax3.axvline(np.mean(scores), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(scores):.3f}')
        ax3.axvline(np.median(scores), color='green', linestyle='--',
                   label=f'Median: {np.median(scores):.3f}')
        ax3.set_title('Score Distribution')
        ax3.set_xlabel('Drift Score')
        ax3.set_ylabel('Frequency')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Confidence scores for pattern types
        ax4 = axes[1, 1]
        patterns = list(pattern_analysis['confidence_scores'].keys())
        confidences = list(pattern_analysis['confidence_scores'].values())
        
        colors = ['red' if p == pattern_analysis['type'] else 'gray' for p in patterns]
        bars = ax4.bar(patterns, confidences, color=colors, alpha=0.7)
        ax4.set_ylim([0, 1])
        ax4.set_ylabel('Confidence')
        ax4.set_title('Pattern Classification Confidence')
        ax4.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, conf in zip(bars, confidences):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{conf:.2f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(self.output_dir, 'pattern_analysis.png'), 
                       bbox_inches='tight', dpi=self.dpi)
        
        return fig
    
    def create_explanation_dashboard(self,
                                    visual_data: Dict,
                                    explanation: Dict,
                                    save: bool = True) -> plt.Figure:
        """Create a comprehensive dashboard with explanation"""
        
        fig = plt.figure(figsize=(16, 10), dpi=self.dpi)
        
        # Create grid
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # Main drift plot (top row, spans 2 columns)
        ax1 = fig.add_subplot(gs[0, :2])
        ax1.plot(visual_data['timestamps'], visual_data['global_scores'], 
                'b-', label='Drift Score', linewidth=2)
        ax1.plot(visual_data['timestamps'], visual_data['thresholds'], 
                'r--', label='Threshold', linewidth=2)
        
        # Highlight drift regions
        for i, flag in enumerate(visual_data['drift_flags']):
            if flag:
                ax1.axvspan(visual_data['timestamps'][i-1] if i>0 else visual_data['timestamps'][i],
                           visual_data['timestamps'][i], alpha=0.2, color='red')
        
        ax1.set_title('Real-Time Drift Detection')
        ax1.set_xlabel('Time')
        ax1.set_ylabel('Drift Score')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Explanation text (top right)
        ax2 = fig.add_subplot(gs[0, 2])
        ax2.axis('off')
        ax2.text(0, 0.9, explanation['explanation'], 
                transform=ax2.transAxes, fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Per-label heatmap (middle row, all columns)
        ax3 = fig.add_subplot(gs[1, :])
        
        # Prepare heatmap data
        label_names = visual_data['label_names']
        n_labels = len(label_names)
        n_windows = len(visual_data['timestamps'])
        
        heatmap_data = np.zeros((n_labels, n_windows))
        for i, label_data in enumerate(visual_data['label_time_series']):
            data_len = min(len(label_data['data']), n_windows)
            heatmap_data[i, :data_len] = label_data['data'][:data_len]
        
        im = ax3.imshow(heatmap_data, aspect='auto', cmap='YlOrRd',
                       interpolation='nearest')
        ax3.set_yticks(range(n_labels))
        ax3.set_yticklabels(label_names)
        ax3.set_xlabel('Time Window')
        ax3.set_title('Per-Label Drift Heatmap')
        plt.colorbar(im, ax=ax3, label='Drift Distance')
        
        # Most affected classes (bottom left)
        ax4 = fig.add_subplot(gs[2, 0])
        if explanation.get('most_affected_classes'):
            classes, scores = zip(*explanation['most_affected_classes'])
            y_pos = np.arange(len(classes))
            ax4.barh(y_pos, scores, color='coral')
            ax4.set_yticks(y_pos)
            ax4.set_yticklabels(classes)
            ax4.set_xlabel('Drift Distance')
            ax4.set_title('Most Affected Classes')
        
        # Distribution changes (bottom middle)
        ax5 = fig.add_subplot(gs[2, 1])
        if explanation.get('distribution_changes'):
            changes = explanation['distribution_changes']
            classes = [c['class'] for c in changes]
            change_pcts = [c['change_pct'] for c in changes]
            colors = ['green' if c['direction'] == 'increased' else 'red' 
                     for c in changes]
            y_pos = np.arange(len(classes))
            ax5.barh(y_pos, change_pcts, color=colors)
            ax5.set_yticks(y_pos)
            ax5.set_yticklabels(classes)
            ax5.set_xlabel('Change (%)')
            ax5.set_title('Distribution Shifts')
        
        # Severity gauge (bottom right)
        ax6 = fig.add_subplot(gs[2, 2])
        severity = explanation['drift_severity']
        confidence = explanation['confidence']
        
        # Create a simple gauge
        ax6.pie([confidence, 1-confidence], 
               colors=['#ff6b6b', '#dddddd'],
               startangle=90,
               counterclock=False)
        centre_circle = plt.Circle((0,0), 0.70, fc='white')
        ax6.add_artist(centre_circle)
        ax6.set_title(f'Severity: {severity}\nConfidence: {confidence:.1%}', 
                     fontsize=10)
        
        plt.suptitle('Drift Detection Explanation Dashboard', fontsize=16, y=1.02)
        
        if save:
            plt.savefig(os.path.join(self.output_dir, 'explanation_dashboard.png'), 
                       bbox_inches='tight', dpi=self.dpi)
        
        return fig