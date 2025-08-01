import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from joblib import dump, load

from src.config import HYPERPARAMETERS, dna_lens
from src.data_preparation.interval_preparator import process_genome
from src.data_utils import (
    RandomEmbeddingDataset,
    RandomOmicsDNADataModule,
    reverse_complement,
)

# Create test data directory
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TEST_DATA_DIR = os.path.join(project_root, "data/test_genome")
TEST_SUBTABLES_DIR = os.path.join(TEST_DATA_DIR, "Subtables")
TEST_SUPPORT_DIR = os.path.join(TEST_DATA_DIR, "SupportFiles")


def get_expected_feature_width(n_features: int) -> int:
    """
    Calculate the smallest power of 2 that's greater than or equal to the number of features.

    Args:
        n_features (int): Number of features

    Returns:
        int: Smallest power of 2 >= n_features
    """
    return 2 ** (n_features - 1).bit_length()


def test_reverse_complement():
    """Test reverse_complement function"""
    assert reverse_complement("ATCG") == "CGAT"
    assert reverse_complement("AAAA") == "TTTT"
    assert reverse_complement("NNNN") == "NNNN"
    assert reverse_complement("") == ""


def test_random_embedding_dataset():
    """Test RandomEmbeddingDataset class"""
    # Load test intervals
    intervals = load(os.path.join(TEST_SUPPORT_DIR, "full_intervals_16384.pkl"))
    intervals = intervals.values[:2]  # Take first two intervals for testing

    interval_types = torch.tensor([[1], [2]])
    left_sub_intervals = np.array(
        [
            [
                intervals[0][0],
                intervals[0][1],
                intervals[0][1] + (intervals[0][2] - intervals[0][1]) // 2,
                intervals[0][3],
                intervals[0][4],
            ],
            [
                intervals[1][0],
                intervals[1][1],
                intervals[1][1] + (intervals[1][2] - intervals[1][1]) // 2,
                intervals[1][3],
                intervals[1][4],
            ],
        ]
    )
    right_sub_intervals = np.array(
        [
            [
                intervals[0][0],
                intervals[0][1] + (intervals[0][2] - intervals[0][1]) // 2,
                intervals[0][2],
                intervals[0][3],
                intervals[0][4],
            ],
            [
                intervals[1][0],
                intervals[1][1] + (intervals[1][2] - intervals[1][1]) // 2,
                intervals[1][2],
                intervals[1][3],
                intervals[1][4],
            ],
        ]
    )

    # Load target features
    target_features = load(os.path.join(TEST_SUPPORT_DIR, "target_features.pkl"))

    dataset = RandomEmbeddingDataset(
        org="test_genome",
        features=target_features,
        left_intervals=left_sub_intervals,
        pad_left_intervals=intervals,
        right_intervals=right_sub_intervals,
        pad_right_intervals=intervals,
        interval_types=interval_types,
        token_len=4,
        table_seq_len=HYPERPARAMETERS["window_sizes"]["test"]["W"],
    )

    # Test getting an item
    item = dataset[0]
    assert len(item) == 13  # Should return 13 components
    (
        left_DNA_tokens, right_DNA_tokens,
        left_DNA_ids, right_DNA_ids,
        left_feature_matr, right_feature_matr,
        left_is_feature_available, right_is_feature_available,
        left_interval, right_interval,
        left_pad_interval, right_pad_interval,
        interval_type
    ) = item

    # Test DNA tokens (left and right)
    assert isinstance(left_DNA_tokens, list)
    assert isinstance(right_DNA_tokens, list)
    assert all(len(token) == 4 for token in left_DNA_tokens)  # token_len = 4
    assert all(len(token) == 4 for token in right_DNA_tokens)  # token_len = 4
    assert all(all(base in "ATCGN" for base in token) for token in left_DNA_tokens)  # Valid DNA bases
    assert all(all(base in "ATCGN" for base in token) for token in right_DNA_tokens)  # Valid DNA bases

    # Test DNA ids (left and right)
    assert isinstance(left_DNA_ids, torch.Tensor)
    assert isinstance(right_DNA_ids, torch.Tensor)
    assert left_DNA_ids.dtype == torch.long
    assert right_DNA_ids.dtype == torch.long
    assert left_DNA_ids.shape[0] == len(left_DNA_tokens)  # One ID per token
    assert right_DNA_ids.shape[0] == len(right_DNA_tokens)  # One ID per token
    assert torch.all(left_DNA_ids >= 0)  # IDs should be non-negative
    assert torch.all(right_DNA_ids >= 0)  # IDs should be non-negative

    # Test feature matrices (left and right)
    assert isinstance(left_feature_matr, torch.Tensor)
    assert isinstance(right_feature_matr, torch.Tensor)
    assert left_feature_matr.is_sparse
    assert right_feature_matr.is_sparse
    assert left_feature_matr.shape[0] == intervals[0][2] - intervals[0][1]  # Height = interval length
    assert right_feature_matr.shape[0] == intervals[0][2] - intervals[0][1]  # Height = interval length
    assert left_feature_matr.shape[1] == get_expected_feature_width(
        len(target_features)
    )  # Width = smallest power of 2 >= number of features
    assert right_feature_matr.shape[1] == get_expected_feature_width(
        len(target_features)
    )  # Width = smallest power of 2 >= number of features
    assert torch.all(left_feature_matr.coalesce().values() >= 0) and torch.all(
        left_feature_matr.coalesce().values() <= 1
    )  # Values should be normalized
    assert torch.all(right_feature_matr.coalesce().values() >= 0) and torch.all(
        right_feature_matr.coalesce().values() <= 1
    )  # Values should be normalized

    # Test feature availability (left and right)
    assert isinstance(left_is_feature_available, torch.Tensor)
    assert isinstance(right_is_feature_available, torch.Tensor)
    assert left_is_feature_available.dtype == torch.bool
    assert right_is_feature_available.dtype == torch.bool
    assert left_is_feature_available.shape[0] == get_expected_feature_width(
        len(target_features)
    )  # Should match number of features
    assert right_is_feature_available.shape[0] == get_expected_feature_width(
        len(target_features)
    )  # Should match number of features
    assert torch.all(
        left_is_feature_available[0 : len(target_features)]
    )  # All features should be available in test data
    assert torch.all(
        right_is_feature_available[0 : len(target_features)]
    )  # All features should be available in test data

    # Test intervals (left and right)
    assert isinstance(left_interval, np.ndarray)
    assert isinstance(right_interval, np.ndarray)
    assert left_interval.shape == (5,)
    assert right_interval.shape == (5,)
    assert left_interval[0] == "chr1"  # Chromosome
    assert right_interval[0] == "chr1"  # Chromosome
    assert int(left_interval[1]) == intervals[0][1]  # Start
    assert int(right_interval[2]) == intervals[0][2]  # End
    assert left_interval[3] in ["+", "-"]  # Strand
    assert right_interval[3] in ["+", "-"]  # Strand
    assert left_interval[4] == "ALL"  # Tissue
    assert right_interval[4] == "ALL"  # Tissue

    # Test pad intervals (left and right)
    assert isinstance(left_pad_interval, np.ndarray)
    assert isinstance(right_pad_interval, np.ndarray)
    assert left_pad_interval.shape == (5,)
    assert right_pad_interval.shape == (5,)
    assert left_pad_interval[0] == "chr1" and right_pad_interval[0] == "chr1"  # Same chromosome
    assert int(left_pad_interval[1]) == intervals[0][1]  # Left start
    assert int(left_pad_interval[2]) == intervals[0][2]  # Left end
    assert int(right_pad_interval[1]) == intervals[0][1]  # Right start
    assert int(right_pad_interval[2]) == intervals[0][2]  # Right end
    assert left_pad_interval[3] == intervals[0][3] and right_pad_interval[3] == intervals[0][3]  # Same strand
    assert left_pad_interval[4] == "ALL" and right_pad_interval[4] == "ALL"  # Same tissue

    # Test interval type
    assert isinstance(interval_type, torch.Tensor)
    assert interval_type.shape == (1,)  # Should be a tensor with one element
    assert interval_type[0] in interval_types  # Should match one of the interval types


def test_random_omics_dna_datamodule():
    """Test RandomOmicsDNADataModule class"""
    # Load target features
    target_features = load(os.path.join(TEST_SUPPORT_DIR, "target_features.pkl"))

    datamodule = RandomOmicsDNADataModule(
        org="test_genome",
        att_seq_len=1024,
        table_seq_len=HYPERPARAMETERS["window_sizes"]["test"]["W"],
        train_size=10,
        test_size=5,
        val_size=5,
        batch_size=2,
        token_len=4,
        tissues=["ALL"],
    )

    # Test prepare_data
    datamodule.prepare_data()
    assert hasattr(datamodule, "target_features")
    assert len(datamodule.target_features) == len(target_features)

    # Test setup for different stages
    datamodule.setup("fit")
    assert hasattr(datamodule, "train_dataset")
    assert len(datamodule.train_dataset) == 10

    datamodule.setup("test")
    assert hasattr(datamodule, "test_dataset")
    assert len(datamodule.test_dataset) == 5

    # Test dataloaders
    train_loader = datamodule.train_dataloader()
    assert len(train_loader) == 5  # 10 samples / batch_size 2 = 5 batches

    val_loader = datamodule.val_dataloader()
    assert len(val_loader) == 3  # 5 samples / batch_size 2 = 3 batches (rounded up)

    test_loader = datamodule.test_dataloader()
    assert len(test_loader) == 1  # 5 samples / (batch_size 2 * 8) = 1 batch
