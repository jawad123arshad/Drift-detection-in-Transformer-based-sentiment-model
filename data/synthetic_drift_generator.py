# # data/synthetic_drift_generator.py
# """
# Generate synthetic concept drift for controlled experiments.
# Supports sudden, incremental, and periodic drift patterns.
# """

# import numpy as np
# import torch
# from torch.utils.data import Dataset, DataLoader
# from typing import Callable, List, Tuple, Optional
# import logging

# logger = logging.getLogger(__name__)

# class DriftGenerator:
#     """Generate synthetic drift in datasets for controlled experiments."""
    
#     def __init__(self, config: dict):
#         self.config = config
#         self.seed = config['project']['seed']
#         np.random.seed(self.seed)
#         torch.manual_seed(self.seed)
        
#     def apply_sudden_drift(self, 
#                            dataset: torch.utils.data.Dataset,
#                            change_point: int,
#                            severity: float = 0.5,
#                            transform_fn: Optional[Callable] = None) -> torch.utils.data.Dataset:
#         """
#         Apply sudden drift at a specific point.
        
#         Args:
#             dataset: Original dataset
#             change_point: Index where drift occurs
#             severity: How severe the drift is (0-1)
#             transform_fn: Custom transformation function
            
#         Returns:
#             Drifted dataset
#         """
#         logger.info(f"Applying sudden drift at point {change_point} with severity {severity}")
        
#         # Create a copy of the dataset
#         drifted_data = []
        
#         for i, (img, label) in enumerate(dataset):
#             if i >= change_point:
#                 if transform_fn:
#                     # Apply custom transformation
#                     img = transform_fn(img)
#                 else:
#                     # Default: add noise and rotate
#                     img = self._add_noise(img, severity)
#                     img = self._rotate_image(img, severity * 30)  # Rotate up to 30 degrees
#             drifted_data.append((img, label))
        
#         return DriftedDataset(drifted_data)
    
#     def apply_incremental_drift(self,
#                                dataset: torch.utils.data.Dataset,
#                                start_point: int,
#                                speed: float = 0.01,
#                                transform_fn: Optional[Callable] = None) -> torch.utils.data.Dataset:
#         """
#         Apply gradual, incremental drift.
        
#         Args:
#             dataset: Original dataset
#             start_point: Where drift starts
#             speed: How fast drift increases
#             transform_fn: Custom transformation
#         """
#         logger.info(f"Applying incremental drift from {start_point} with speed {speed}")
        
#         drifted_data = []
#         total_samples = len(dataset)
        
#         for i, (img, label) in enumerate(dataset):
#             if i >= start_point:
#                 # Drift severity increases linearly
#                 progress = (i - start_point) / (total_samples - start_point)
#                 severity = min(progress * speed * 100, 0.9)  # Cap at 0.9
                
#                 if transform_fn:
#                     img = transform_fn(img, severity)
#                 else:
#                     img = self._add_noise(img, severity)
#                     img = self._rotate_image(img, severity * 20)
#             drifted_data.append((img, label))
        
#         return DriftedDataset(drifted_data)
    
#     def apply_periodic_drift(self,
#                             dataset: torch.utils.data.Dataset,
#                             period: int = 100,
#                             amplitude: float = 0.4,
#                             transform_fn: Optional[Callable] = None) -> torch.utils.data.Dataset:
#         """
#         Apply periodic (cyclic) drift.
        
#         Args:
#             dataset: Original dataset
#             period: Length of one cycle
#             amplitude: Maximum drift severity
#             transform_fn: Custom transformation
#         """
#         logger.info(f"Applying periodic drift with period {period}, amplitude {amplitude}")
        
#         drifted_data = []
        
#         for i, (img, label) in enumerate(dataset):
#             # Severity follows a sine wave pattern
#             severity = amplitude * (0.5 + 0.5 * np.sin(2 * np.pi * i / period))
            
#             if transform_fn:
#                 img = transform_fn(img, severity)
#             else:
#                 img = self._add_noise(img, severity)
#                 img = self._rotate_image(img, severity * 15)
            
#             drifted_data.append((img, label))
        
#         return DriftedDataset(drifted_data)
    
#     def create_drift_stream(self,
#                            dataset: torch.utils.data.Dataset,
#                            drift_type: str,
#                            **kwargs) -> DataLoader:
#         """
#         Create a dataloader with specified drift pattern.
        
#         Args:
#             dataset: Base dataset
#             drift_type: 'sudden', 'incremental', or 'periodic'
#             **kwargs: Parameters for the drift type
        
#         Returns:
#             DataLoader with drifted data
#         """
#         if drift_type == 'sudden':
#             drifted_dataset = self.apply_sudden_drift(
#                 dataset, 
#                 kwargs.get('change_point', 500),
#                 kwargs.get('severity', 0.5)
#             )
#         elif drift_type == 'incremental':
#             drifted_dataset = self.apply_incremental_drift(
#                 dataset,
#                 kwargs.get('start_point', 500),
#                 kwargs.get('speed', 0.01)
#             )
#         elif drift_type == 'periodic':
#             drifted_dataset = self.apply_periodic_drift(
#                 dataset,
#                 kwargs.get('period', 100),
#                 kwargs.get('amplitude', 0.4)
#             )
#         else:
#             raise ValueError(f"Unknown drift type: {drift_type}")
        
#         return DataLoader(
#             drifted_dataset,
#             batch_size=self.config['data']['batch_size'],
#             shuffle=False,
#             num_workers=self.config['data']['num_workers']
#         )
    
#     def _add_noise(self, img: torch.Tensor, severity: float) -> torch.Tensor:
#         """Add Gaussian noise to image"""
#         noise = torch.randn_like(img) * severity * 0.1
#         return torch.clamp(img + noise, 0, 1)
    
#     def _rotate_image(self, img: torch.Tensor, angle: float) -> torch.Tensor:
#         """Rotate image by specified angle"""
#         from torchvision import transforms
#         rotator = transforms.RandomRotation(degrees=(angle, angle))
#         return rotator(img)


# class DriftedDataset(Dataset):
#     """Wrapper for drifted dataset"""
    
#     def __init__(self, data: List[Tuple]):
#         self.data = data
    
#     def __len__(self):
#         return len(self.data)
    
#     def __getitem__(self, idx):
#         return self.data[idx]


# data/synthetic_drift_generator.py

"""
High-performance synthetic drift generator.
Applies drift lazily (on-the-fly) for scalability.
Supports sudden, incremental, and periodic drift.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF
from typing import Callable, Optional
import logging
import math

logger = logging.getLogger(__name__)


class DriftGenerator:
    """
    Generates synthetic concept drift patterns dynamically.

    Unlike naive implementations, drift is applied lazily
    in __getitem__ for memory efficiency and speed.
    """

    def __init__(self, config: dict):
        self.config = config
        self.seed = config['project']['seed']

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

    def create_drift_stream(
        self,
        dataset: Dataset,
        drift_type: str,
        **kwargs
    ) -> DataLoader:
        """
        Wrap dataset with drift logic and return streaming DataLoader.
        """

        drifted_dataset = LazyDriftDataset(
            base_dataset=dataset,
            drift_type=drift_type,
            config=kwargs
        )

        return DataLoader(
            drifted_dataset,
            batch_size=self.config['data']['batch_size'],
            shuffle=False,
            num_workers=self.config['data']['num_workers'],
            pin_memory=True,
            persistent_workers=True
        )


class LazyDriftDataset(Dataset):
    """
    Dataset wrapper that applies drift dynamically.

    No data copying.
    No RAM explosion.
    Production-ready streaming design.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        drift_type: str,
        config: dict
    ):
        self.dataset = base_dataset
        self.drift_type = drift_type
        self.config = config
        self.total_samples = len(base_dataset)

    def __len__(self):
        return self.total_samples

    def __getitem__(self, idx):
        img, label = self.dataset[idx]

        severity = self._compute_severity(idx)

        if severity > 0:
            img = self._apply_drift(img, severity)

        return img, label

    # ----------------------------------------
    # Drift Logic
    # ----------------------------------------

    def _compute_severity(self, idx: int) -> float:
        """
        Compute drift severity based on drift type.
        """

        if self.drift_type == "sudden":
            change_point = self.config.get("change_point", 500)
            return self.config.get("severity", 0.5) if idx >= change_point else 0.0

        elif self.drift_type == "incremental":
            start = self.config.get("start_point", 500)
            speed = self.config.get("speed", 0.01)

            if idx < start:
                return 0.0

            progress = (idx - start) / (self.total_samples - start)
            return min(progress * speed * 100, 0.9)

        elif self.drift_type == "periodic":
            period = self.config.get("period", 100)
            amplitude = self.config.get("amplitude", 0.4)

            return amplitude * (0.5 + 0.5 * math.sin(2 * math.pi * idx / period))

        else:
            raise ValueError(f"Unknown drift type: {self.drift_type}")

    def _apply_drift(self, img: torch.Tensor, severity: float):
        """
        Apply noise + rotation efficiently.
        """

        # Add Gaussian noise
        noise = torch.randn_like(img) * severity * 0.1
        img = torch.clamp(img + noise, 0, 1)

        # Deterministic rotation (faster than RandomRotation)
        angle = severity * 20
        img = TF.rotate(img, angle)

        return img