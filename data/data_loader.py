# # data/data_loader.py
# """
# Data loading utilities for the drift detection project.
# Supports multiple datasets with consistent interface.
# """

# import torch
# import torchvision
# import torchvision.transforms as transforms
# from torch.utils.data import DataLoader, Subset
# import numpy as np
# from typing import Tuple, Dict, Optional
# import logging

# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)

# class DataLoaderFactory:
#     """Factory class to create data loaders for different datasets."""
    
#     def __init__(self, config: dict):
#         self.config = config
#         self.dataset_name = config['data']['dataset']
#         self.batch_size = config['data']['batch_size']
#         self.num_workers = config['data']['num_workers']
#         self.seed = config['project']['seed']
        
#         # Set random seed for reproducibility
#         torch.manual_seed(self.seed)
#         np.random.seed(self.seed)
        
#     def get_data_loaders(self) -> Tuple[DataLoader, DataLoader, Dict]:
#         """
#         Returns train_loader, test_loader, and class_names
#         """
#         if self.dataset_name.lower() == 'cifar10':
#             return self._load_cifar10()
#         elif self.dataset_name.lower() == 'mnist':
#             return self._load_mnist()
#         elif self.dataset_name.lower() == 'fashion_mnist':
#             return self._load_fashion_mnist()
#         else:
#             raise ValueError(f"Dataset {self.dataset_name} not supported")
    
#     def _load_cifar10(self) -> Tuple[DataLoader, DataLoader, Dict]:
#         """Load CIFAR-10 dataset"""
#         logger.info("Loading CIFAR-10 dataset...")
        
#         # Define transforms
#         transform_train = transforms.Compose([
#             transforms.RandomHorizontalFlip(),
#             transforms.RandomCrop(32, padding=4),
#             transforms.ToTensor(),
#             transforms.Normalize((0.4914, 0.4822, 0.4465), 
#                                (0.2023, 0.1994, 0.2010))
#         ])
        
#         transform_test = transforms.Compose([
#             transforms.ToTensor(),
#             transforms.Normalize((0.4914, 0.4822, 0.4465), 
#                                (0.2023, 0.1994, 0.2010))
#         ])
        
#         # Load datasets
#         trainset = torchvision.datasets.CIFAR10(
#             root='./data', train=True, download=True, transform=transform_train
#         )
#         testset = torchvision.datasets.CIFAR10(
#             root='./data', train=False, download=True, transform=transform_test
#         )
        
#         # Split train into train/val
#         train_size = int((1 - self.config['data']['validation_split']) * len(trainset))
#         val_size = len(trainset) - train_size
#         trainset, valset = torch.utils.data.random_split(
#             trainset, [train_size, val_size]
#         )
        
#         # Create loaders
#         train_loader = DataLoader(
#             trainset, batch_size=self.batch_size, 
#             shuffle=True, num_workers=self.num_workers
#         )
#         val_loader = DataLoader(
#             valset, batch_size=self.batch_size, 
#             shuffle=False, num_workers=self.num_workers
#         )
#         test_loader = DataLoader(
#             testset, batch_size=self.batch_size, 
#             shuffle=False, num_workers=self.num_workers
#         )
        
#         class_names = {
#             0: 'airplane', 1: 'automobile', 2: 'bird', 3: 'cat', 4: 'deer',
#             5: 'dog', 6: 'frog', 7: 'horse', 8: 'ship', 9: 'truck'
#         }
        
#         logger.info(f"CIFAR-10 loaded: {len(trainset)} train, {len(valset)} val, {len(testset)} test")
#         return train_loader, test_loader, class_names
    
#     def _load_mnist(self) -> Tuple[DataLoader, DataLoader, Dict]:
#         """Load MNIST dataset"""
#         logger.info("Loading MNIST dataset...")
        
#         transform = transforms.Compose([
#             transforms.ToTensor(),
#             transforms.Normalize((0.1307,), (0.3081,))
#         ])
        
#         trainset = torchvision.datasets.MNIST(
#             root='./data', train=True, download=True, transform=transform
#         )
#         testset = torchvision.datasets.MNIST(
#             root='./data', train=False, download=True, transform=transform
#         )
        
#         train_size = int((1 - self.config['data']['validation_split']) * len(trainset))
#         val_size = len(trainset) - train_size
#         trainset, valset = torch.utils.data.random_split(
#             trainset, [train_size, val_size]
#         )
        
#         train_loader = DataLoader(
#             trainset, batch_size=self.batch_size, 
#             shuffle=True, num_workers=self.num_workers
#         )
#         val_loader = DataLoader(
#             valset, batch_size=self.batch_size, 
#             shuffle=False, num_workers=self.num_workers
#         )
#         test_loader = DataLoader(
#             testset, batch_size=self.batch_size, 
#             shuffle=False, num_workers=self.num_workers
#         )
        
#         class_names = {i: str(i) for i in range(10)}
        
#         logger.info(f"MNIST loaded: {len(trainset)} train, {len(valset)} val, {len(testset)} test")
#         return train_loader, test_loader, class_names
    
#     def _load_fashion_mnist(self) -> Tuple[DataLoader, DataLoader, Dict]:
#         """Load Fashion-MNIST dataset"""
#         logger.info("Loading Fashion-MNIST dataset...")
        
#         transform = transforms.Compose([
#             transforms.ToTensor(),
#             transforms.Normalize((0.2860,), (0.3530,))
#         ])
        
#         trainset = torchvision.datasets.FashionMNIST(
#             root='./data', train=True, download=True, transform=transform
#         )
#         testset = torchvision.datasets.FashionMNIST(
#             root='./data', train=False, download=True, transform=transform
#         )
        
#         train_size = int((1 - self.config['data']['validation_split']) * len(trainset))
#         val_size = len(trainset) - train_size
#         trainset, valset = torch.utils.data.random_split(
#             trainset, [train_size, val_size]
#         )
        
#         train_loader = DataLoader(
#             trainset, batch_size=self.batch_size, 
#             shuffle=True, num_workers=self.num_workers
#         )
#         val_loader = DataLoader(
#             valset, batch_size=self.batch_size, 
#             shuffle=False, num_workers=self.num_workers
#         )
#         test_loader = DataLoader(
#             testset, batch_size=self.batch_size, 
#             shuffle=False, num_workers=self.num_workers
#         )
        
#         class_names = {
#             0: 'T-shirt/top', 1: 'Trouser', 2: 'Pullover', 3: 'Dress', 4: 'Coat',
#             5: 'Sandal', 6: 'Shirt', 7: 'Sneaker', 8: 'Bag', 9: 'Ankle boot'
#         }
        
#         logger.info(f"Fashion-MNIST loaded: {len(trainset)} train, {len(valset)} val, {len(testset)} test")
#         return train_loader, test_loader, class_names




# data/data_loader_optimized.py

"""
Optimized DataLoaderFactory
Designed for:
- CPU efficiency
- Reproducibility
- Clean architecture
- Reduced duplication
"""

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
import numpy as np
from typing import Tuple, Dict
import logging
import os

logger = logging.getLogger(__name__)


class DataLoaderFactory:
    """
    Factory class to create dataset loaders.

    Improvements:
    - Deterministic splitting
    - Hardware-aware DataLoader config
    - Reduced duplication
    - Cleaner dataset selection
    """

    def __init__(self, config: dict):

        self.config = config
        self.dataset_name = config["data"]["dataset"].lower()
        self.batch_size = config["data"]["batch_size"]
        self.num_workers = min(
            config["data"]["num_workers"],
            os.cpu_count() or 4
        )

        self.validation_split = config["data"].get("validation_split", 0.1)
        self.seed = config["project"]["seed"]

        self.data_root = config["data"].get("data_root", "./data")

        # Set reproducibility
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        # Ensure deterministic behavior
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # ============================================================
    # MAIN ENTRY
    # ============================================================

    def get_data_loaders(self) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:

        dataset, class_names, transform_train, transform_test = \
            self._load_dataset()

        # Deterministic split
        generator = torch.Generator().manual_seed(self.seed)

        train_size = int((1 - self.validation_split) * len(dataset["train"]))
        val_size = len(dataset["train"]) - train_size

        trainset, valset = random_split(
            dataset["train"],
            [train_size, val_size],
            generator=generator
        )

        train_loader = self._create_loader(trainset, shuffle=True)
        val_loader = self._create_loader(valset, shuffle=False)
        test_loader = self._create_loader(dataset["test"], shuffle=False)

        logger.info(
            f"{self.dataset_name.upper()} loaded: "
            f"{train_size} train | {val_size} val | "
            f"{len(dataset['test'])} test"
        )

        return train_loader, val_loader, test_loader, class_names

    # ============================================================
    # DATASET SELECTION
    # ============================================================

    def _load_dataset(self):

        if self.dataset_name == "cifar10":
            return self._cifar10()
        elif self.dataset_name == "mnist":
            return self._mnist()
        elif self.dataset_name == "fashion_mnist":
            return self._fashion_mnist()
        else:
            raise ValueError(f"Unsupported dataset: {self.dataset_name}")

    # ============================================================
    # CIFAR10
    # ============================================================

    def _cifar10(self):

        transform_train = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.4914, 0.4822, 0.4465),
                (0.2023, 0.1994, 0.2010)
            ),
        ])

        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                (0.4914, 0.4822, 0.4465),
                (0.2023, 0.1994, 0.2010)
            ),
        ])

        trainset = torchvision.datasets.CIFAR10(
            root=self.data_root,
            train=True,
            download=True,
            transform=transform_train,
        )

        testset = torchvision.datasets.CIFAR10(
            root=self.data_root,
            train=False,
            download=True,
            transform=transform_test,
        )

        class_names = {i: name for i, name in enumerate(trainset.classes)}

        return {"train": trainset, "test": testset}, class_names, transform_train, transform_test

    # ============================================================
    # MNIST
    # ============================================================

    def _mnist(self):

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])

        trainset = torchvision.datasets.MNIST(
            root=self.data_root,
            train=True,
            download=True,
            transform=transform,
        )

        testset = torchvision.datasets.MNIST(
            root=self.data_root,
            train=False,
            download=True,
            transform=transform,
        )

        class_names = {i: str(i) for i in range(10)}

        return {"train": trainset, "test": testset}, class_names, transform, transform

    # ============================================================
    # FASHION MNIST
    # ============================================================

    def _fashion_mnist(self):

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,)),
        ])

        trainset = torchvision.datasets.FashionMNIST(
            root=self.data_root,
            train=True,
            download=True,
            transform=transform,
        )

        testset = torchvision.datasets.FashionMNIST(
            root=self.data_root,
            train=False,
            download=True,
            transform=transform,
        )

        class_names = {i: name for i, name in enumerate(trainset.classes)}

        return {"train": trainset, "test": testset}, class_names, transform, transform

    # ============================================================
    # LOADER CREATION
    # ============================================================

    def _create_loader(self, dataset, shuffle: bool):

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=True,  # Faster GPU transfer (safe even on CPU)
            persistent_workers=True if self.num_workers > 0 else False,
        )