# # models/feature_extractor.py
# """
# Feature extraction using pre-trained deep learning models.
# Extracts embeddings for drift detection.
# """

# import torch
# import torch.nn as nn
# import torchvision.models as models
# from typing import Dict, List, Optional
# import numpy as np
# from tqdm import tqdm
# import logging

# logger = logging.getLogger(__name__)

# class FeatureExtractor:
#     """
#     Extract features/embeddings from images using pre-trained models.
#     """
    
#     def __init__(self, config: dict):
#         self.config = config
#         self.device = torch.device(config['model']['device'] if 
#                                    torch.cuda.is_available() else 'cpu')
#         self.model = self._load_model()
#         self.embedding_dim = config['model']['embedding_dim']
        
#         logger.info(f"Feature extractor initialized on {self.device}")
        
#     def _load_model(self) -> nn.Module:
#         """Load pre-trained model and remove classifier head"""
#         model_type = self.config['model']['type']
        
#         if model_type == 'resnet18':
#             model = models.resnet18(pretrained=True)
#             # Remove the final classification layer
#             model = nn.Sequential(*list(model.children())[:-1])
#         elif model_type == 'resnet50':
#             model = models.resnet50(pretrained=True)
#             model = nn.Sequential(*list(model.children())[:-1])
#         else:
#             raise ValueError(f"Model {model_type} not supported")
        
#         model = model.to(self.device)
#         model.eval()
        
#         logger.info(f"Loaded {model_type} model")
#         return model
    
#     def extract_features(self, 
#                         dataloader: torch.utils.data.DataLoader,
#                         n_samples: Optional[int] = None) -> np.ndarray:
#         """
#         Extract features for all samples in dataloader.
        
#         Returns:
#             numpy array of shape (n_samples, embedding_dim)
#         """
#         features = []
#         labels = []
        
#         with torch.no_grad():
#             for i, (images, targets) in enumerate(tqdm(dataloader, desc="Extracting features")):
#                 if n_samples and i * dataloader.batch_size >= n_samples:
#                     break
                    
#                 images = images.to(self.device)
#                 batch_features = self.model(images)
#                 batch_features = batch_features.squeeze(-1).squeeze(-1)  # Remove spatial dimensions
                
#                 features.append(batch_features.cpu().numpy())
#                 labels.extend(targets.numpy())
        
#         features = np.vstack(features)
#         labels = np.array(labels)
        
#         logger.info(f"Extracted {len(features)} features with shape {features.shape}")
#         return features, labels
    
#     def extract_features_batched(self, 
#                                 images: torch.Tensor) -> np.ndarray:
#         """Extract features for a batch of images"""
#         with torch.no_grad():
#             images = images.to(self.device)
#             features = self.model(images)
#             features = features.squeeze(-1).squeeze(-1)
#         return features.cpu().numpy()





"""
Production-Optimized Feature Extractor

Extracts embeddings from pre-trained CNN backbones
for drift detection pipelines.

Optimizations:
- Modern torchvision weights API (no deprecation warnings)
- torch.inference_mode() (faster than no_grad)
- Mixed precision support (optional)
- Memory-efficient preallocation
- Proper n_samples handling
- Automatic embedding dimension detection
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import (
    ResNet18_Weights,
    ResNet50_Weights
)
from typing import Optional, Tuple
import numpy as np
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """
    Extract deep embeddings using pretrained CNN backbone.

    Designed for high-throughput drift detection pipelines.
    """

    def __init__(self, config: dict):
        self.config = config

        self.device = torch.device(
            config["model"]["device"]
            if torch.cuda.is_available()
            else "cpu"
        )

        self.use_amp = config["model"].get("use_mixed_precision", False)

        self.model = self._load_model()
        self.embedding_dim = self._infer_embedding_dim()

        logger.info(f"Feature extractor initialized on {self.device}")
        logger.info(f"Embedding dimension: {self.embedding_dim}")

    # ======================================================
    # Model Loading
    # ======================================================

    def _load_model(self) -> nn.Module:
        """
        Load pretrained backbone and remove classifier head.
        Uses modern torchvision weights API.
        """
        model_type = self.config["model"]["type"]

        if model_type == "resnet18":
            weights = ResNet18_Weights.DEFAULT
            backbone = models.resnet18(weights=weights)
        elif model_type == "resnet50":
            weights = ResNet50_Weights.DEFAULT
            backbone = models.resnet50(weights=weights)
        else:
            raise ValueError(f"Model {model_type} not supported")

        # Remove final classification layer
        model = nn.Sequential(*list(backbone.children())[:-1])

        model.to(self.device)
        model.eval()

        logger.info(f"Loaded {model_type} with pretrained weights")
        return model

    def _infer_embedding_dim(self) -> int:
        """
        Automatically infer embedding dimension using dummy forward pass.
        """
        dummy = torch.zeros(1, 3, 224, 224).to(self.device)
        with torch.inference_mode():
            output = self.model(dummy)
        return output.view(1, -1).shape[1]

    # ======================================================
    # Feature Extraction
    # ======================================================

    def extract_features(
        self,
        dataloader: torch.utils.data.DataLoader,
        n_samples: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract embeddings from entire dataloader.

        Parameters:
        ----------
        dataloader : DataLoader
        n_samples : Optional[int]
            Limit number of samples extracted.

        Returns:
        -------
        features : np.ndarray (N, embedding_dim)
        labels   : np.ndarray (N,)
        """

        total_samples = (
            min(n_samples, len(dataloader.dataset))
            if n_samples
            else len(dataloader.dataset)
        )

        features = np.zeros((total_samples, self.embedding_dim), dtype=np.float32)
        labels = np.zeros(total_samples, dtype=np.int64)

        sample_idx = 0

        with torch.inference_mode():
            for images, targets in tqdm(
                dataloader, desc="Extracting features"
            ):
                batch_size = images.size(0)

                # Stop if reached limit
                if n_samples and sample_idx >= n_samples:
                    break

                images = images.to(self.device, non_blocking=True)

                if self.use_amp and self.device.type == "cuda":
                    with torch.cuda.amp.autocast():
                        batch_features = self.model(images)
                else:
                    batch_features = self.model(images)

                batch_features = batch_features.view(batch_size, -1)

                remaining = total_samples - sample_idx
                current_batch = min(batch_size, remaining)

                features[
                    sample_idx : sample_idx + current_batch
                ] = batch_features[:current_batch].cpu().numpy()

                labels[
                    sample_idx : sample_idx + current_batch
                ] = targets[:current_batch].cpu().numpy()

                sample_idx += current_batch

        logger.info(
            f"Extracted {sample_idx} features with shape {features.shape}"
        )

        return features[:sample_idx], labels[:sample_idx]

    # ======================================================
    # Single Batch Extraction
    # ======================================================

    def extract_features_batched(
        self, images: torch.Tensor
    ) -> np.ndarray:
        """
        Extract embeddings from a single tensor batch.
        """

        with torch.inference_mode():

            images = images.to(self.device, non_blocking=True)

            if self.use_amp and self.device.type == "cuda":
                with torch.cuda.amp.autocast():
                    features = self.model(images)
            else:
                features = self.model(images)

            features = features.view(images.size(0), -1)

        return features.cpu().numpy()