import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from joblib import load

from src.data_preparation.omics_generator import get_subset_table
from src.data_utils import reverse_complement
from src.config import HYPERPARAMETERS

TABLE_W = str(HYPERPARAMETERS["window_sizes"]["test"]["W"])


def test_reverse_complement():
    """Test reverse_complement function"""
    assert reverse_complement("ATCG") == "CGAT"
    assert reverse_complement("AAAA") == "TTTT"
    assert reverse_complement("NNNN") == "NNNN"
    assert reverse_complement("") == ""


def test_get_subset_table():
    """Test get_subset_table function with real data"""
    # Load a real omics file
    data_path = f"data/test_genome/Subtables/omics/ALL/chr1/0_{TABLE_W}.pkl"
    target_df = load(data_path)
    # Test case 1: Extract a subset that should contain multiple features
    result = get_subset_table(target_df, "test_feature", "chr1", 1000, 3000)
    assert len(result) > 0
    assert all(result["Chromosome"] == "chr1")
    assert all(result["feature_name"] == "test_feature")
    assert result["End"].min() >= 1000
    assert result["Start"].max() <= 3000

    # Test case 2: Extract a subset that should contain specific features
    result = get_subset_table(target_df, "feature1", "chr1", 1000, 2000)
    assert len(result) > 0
    assert all(result["feature_name"] == "feature1")

    # Test case 4: Extract a subset at the boundary of the interval
    result = get_subset_table(target_df, "test_feature", "chr1", 16300, 16384)
    assert len(result) > 0
    assert result["Start"].max() <= 16384


def test_bed_file_representation():
    """Test that bed files are correctly represented in the data pipeline"""
    # Load the omics data
    data_path = f"data/test_genome/Subtables/omics/ALL/chr1/0_{TABLE_W}.pkl"
    data = load(data_path)
    # Verify data structure
    assert isinstance(data, pd.DataFrame)
    required_columns = ["Chromosome", "Start", "End", "Name", "feature_name"]
    assert all(col in data.columns for col in required_columns)

    # Verify data validity
    assert all(data["Start"] < data["End"])
    assert all(data["Chromosome"] == "chr1")

    # Load feature availability
    avl_path = "data/test_genome/Subtables/avl/ALL.pkl"
    available_features = load(avl_path)
    assert all(data["feature_name"].isin(available_features))

    # Verify that all features are represented in the data
    unique_features = data["feature_name"].unique()
    assert set(unique_features).issubset(set(available_features))
