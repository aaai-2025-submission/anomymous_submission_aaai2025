import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from joblib import load

from src.config import HYPERPARAMETERS, dna_lens
from src.data_preparation.omics_generator import get_subset_table
from src.data_utils import (
    RandomEmbeddingDataset,
    RandomOmicsDNADataModule,
    reverse_complement,
    COMPLEMENT
)

TABLE_W = str(HYPERPARAMETERS["window_sizes"]["test"]["W"])


def test_get_subset_table():
    """Test get_subset_table function with real data"""
    # Load a real omics file
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    data_path = os.path.join(project_root, f"data/test_genome/Subtables/omics/ALL/chr1/0_{TABLE_W}.pkl")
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


def test_random_embedding_dataset():
    """Test RandomEmbeddingDataset with real data"""
    # Load real intervals and features
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    data_path = os.path.join(project_root, "data/test_genome/SupportFiles")
    features = load(os.path.join(data_path, "target_features.pkl"))
    # Create test intervals with both strands
    test_intervals = np.array(
        [["chr1", "0", "16384", "+", "ALL"], 
         ["chr1", "0", "16384", "-", "ALL"]]
    )

    interval_types = torch.tensor([[1], [2]])
    left_sub_intervals = np.array(
        [["chr1", "0", "8192", "+", "ALL"], 
         ["chr1", "0", "8192", "-", "ALL"]]
    )
    right_sub_intervals = np.array(
        [["chr1", "8192", "16384", "+", "ALL"], 
         ["chr1", "8192", "16384", "-", "ALL"]]
    )

    dataset = RandomEmbeddingDataset(
        org="test_genome",
        features=features,
        pad_left_intervals=test_intervals,
        pad_right_intervals=test_intervals,
        interval_types=interval_types,
        left_intervals=left_sub_intervals,
        right_intervals=right_sub_intervals,
        token_len=4,
        table_seq_len=int(TABLE_W),
    )

    # Get items for both intervals
    item0 = dataset[0]  # Positive strand
    item1 = dataset[1]  # Negative strand

    (
        left_DNA_tokens,
        right_DNA_tokens,
        left_DNA_ids,
        right_DNA_ids,
        left_feature_matr,
        right_feature_matr,
        left_is_feature_available,
        right_is_feature_available,
        left_interval,
        right_interval,
        left_pad_interval,
        right_pad_interval,
        interval_type
    ) = item0
    (
        left_DNA_tokens_rev,
        right_DNA_tokens_rev,
        left_DNA_ids_rev,
        right_DNA_ids_rev,
        left_feature_matr_rev,
        right_feature_matr_rev,
        left_is_feature_available_rev,
        right_is_feature_available_rev,
        left_interval_rev,
        right_interval_rev,
        left_pad_interval_rev,
        right_pad_interval_rev,
        interval_type_rev
    ) = item1

    # Test DNA sequence properties
    assert len(left_DNA_tokens) > 0
    assert all(len(token) == 4 for token in left_DNA_tokens)
    assert all(all(base in "ATCGN" for base in token) for token in left_DNA_tokens)

    # Test feature matrix properties
    assert left_feature_matr.is_sparse
    assert left_feature_matr.shape[0] == int(left_pad_interval[2]) - int(left_pad_interval[1])
    assert left_feature_matr.shape[1] == 2 ** np.ceil(np.log2(len(features)))
    left_feature_matr = left_feature_matr.coalesce()  # Coalesce the sparse tensor
    assert torch.all(left_feature_matr.values() >= 0) and torch.all(left_feature_matr.values() <= 1)

    # Test feature availability
    assert left_is_feature_available.shape[0] == 2 ** np.ceil(np.log2(len(features)))
    assert torch.all(left_is_feature_available[: len(features)])  # Available features should be True

    # Test interval properties
    assert left_pad_interval[0] == test_intervals[0][0]  # Chromosome
    assert int(left_pad_interval[1]) == int(test_intervals[0][1])  # Start
    assert int(left_pad_interval[2]) == int(test_intervals[0][2])  # End
    assert left_pad_interval[3] == test_intervals[0][3]  # Strand
    assert left_pad_interval[4] == test_intervals[0][4]  # Tissue

    # Test sub-interval properties
    assert left_interval[0] == right_interval[0]  # Same chromosome
    assert int(left_interval[1]) == int(test_intervals[0][1])  # Left start matches interval start
    assert int(right_interval[2]) == int(test_intervals[0][2])  # Right end matches interval end
    assert left_interval[3] == right_interval[3]  # Same strand
    assert left_interval[4] == right_interval[4]  # Same tissue

    # Test that DNA sequences are reversed between intervals
    assert left_DNA_tokens[0] == reverse_complement(left_DNA_tokens_rev[0])
    assert right_DNA_tokens[0] == reverse_complement(right_DNA_tokens_rev[0])

    # Test that feature matrices are reversed between intervals
    left_feature_matr = left_feature_matr.coalesce()
    right_feature_matr = right_feature_matr.coalesce()

    # Convert sparse tensors to dense for comparison
    dense_left_feature_matr = left_feature_matr.to_dense()
    dense_right_feature_matr = right_feature_matr.to_dense()

    # Check that the feature matrices are reversed
    assert torch.allclose(dense_left_feature_matr, dense_right_feature_matr)
    assert torch.allclose(dense_left_feature_matr, left_feature_matr_rev.to_dense().flip(0))


def test_bed_file_representation():
    """Test that bed files are correctly represented in the data pipeline"""
    # Load the omics data
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    data_path = os.path.join(project_root, f"data/test_genome/Subtables/omics/ALL/chr1/0_{TABLE_W}.pkl")
    data = load(data_path)
    # Verify data structure
    assert isinstance(data, pd.DataFrame)
    required_columns = ["Chromosome", "Start", "End", "Name", "feature_name"]
    assert all(col in data.columns for col in required_columns)

    # Verify data validity
    assert all(data["Start"] < data["End"])
    assert all(data["Chromosome"] == "chr1")

    # Load feature availability
    avl_path = os.path.join(project_root, "data/test_genome/Subtables/avl/ALL.pkl")
    available_features = load(avl_path)
    assert all(data["feature_name"].isin(available_features))

    # Verify that all features are represented in the data
    unique_features = data["feature_name"].unique()
    assert set(unique_features).issubset(set(available_features))


def test_random_embedding_dataset_matches_omics():
    """Test that RandomEmbeddingDataset produces DNA sequences and matrices matching OMICS data"""
    # Load real intervals and features
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    data_path = os.path.join(project_root, "data/test_genome/SupportFiles")
    features = load(os.path.join(data_path, "target_features.pkl"))

    # Create dataset
    dataset = RandomEmbeddingDataset(
        org="test_genome",
        features=features,
        pad_left_intervals=np.array([["chr1", "0", TABLE_W, "+", "ALL"]]),
        pad_right_intervals=np.array([["chr1", "0", TABLE_W, "+", "ALL"]]),
        interval_types=torch.tensor([[1]]),
        left_intervals=np.array([["chr1", "0", str(int(TABLE_W) // 2), "+", "ALL"]]),
        right_intervals=np.array([["chr1", str(int(TABLE_W) // 2), TABLE_W, "+", "ALL"]]),
        token_len=4,
        table_seq_len=int(TABLE_W),
    )

    # Get dataset item
    (
        left_DNA_tokens, right_DNA_tokens,
        left_DNA_ids, right_DNA_ids,
        left_feature_matr, right_feature_matr,
        left_is_feature_available, right_is_feature_available,
        left_interval, right_interval,
        left_pad_interval, right_pad_interval,
        interval_type
    ) = dataset[0]

    # Create a matrix from all BED files
    omics_dir = os.path.join(project_root, "data/test_genome/OMICS")
    omics_files = []
    for root, dirs, files in os.walk(omics_dir):
        for file in files:
            if file.endswith(".bed"):
                # Get relative path from omics_dir
                rel_path = os.path.relpath(os.path.join(root, file), omics_dir)
                omics_files.append(rel_path)

    # Initialize a sparse matrix for the entire interval
    from scipy import sparse

    bed_matrix = sparse.lil_matrix((int(TABLE_W), len(features)))

    # Process each BED file
    for bed_file in omics_files:
        bed_path = os.path.join(omics_dir, bed_file)
        bed_data = pd.read_csv(
            bed_path, sep="\t", header=None, names=["Chromosome", "Start", "End", "Score"]
        )
        # Filter for chr1 and our interval
        bed_data = bed_data[
            (bed_data["Chromosome"] == "chr1")
            & (bed_data["Start"] <= int(TABLE_W))
        ]
        # Add features to the matrix
        for _, row in bed_data.iterrows():
            feature_name = bed_file.split("/")[2].split(".")[1]
            if feature_name in features:
                feature_idx = features.index(feature_name)
                start = row["Start"]
                end = row["End"]
                bed_matrix[start:end, feature_idx] = row["Score"] / 1000
            else:
                raise ValueError(f"Feature {feature_name} not found in features")
    # Convert to COO format for comparison
    bed_matrix = np.asarray(bed_matrix.toarray()).astype(np.float32)

    # Convert dataset's feature matrix to COO format
    feature_matr = np.asarray(left_feature_matr.to_dense().numpy()).astype(np.float32)

    # Convert both to dense for detailed comparison
    bed_dense = bed_matrix
    feature_dense = feature_matr

    # Compare the matrices element by element
    assert np.allclose(bed_dense, feature_dense[:, :len(features)], rtol=1e-5, atol=1e-5)

    # Verify DNA sequence properties
    assert len(left_DNA_tokens) == int(TABLE_W)
    assert len(right_DNA_tokens) == int(TABLE_W)
    assert all(len(token) == 4 for token in left_DNA_tokens)
    assert all(len(token) == 4 for token in right_DNA_tokens)
    assert all(all(base in "ATCGN" for base in token) for token in left_DNA_tokens)
    assert all(all(base in "ATCGN" for base in token) for token in right_DNA_tokens)

    # Verify padded interval properties match
    assert left_pad_interval[0] == "chr1"
    assert left_pad_interval[1] == "0"
    assert left_pad_interval[2] == TABLE_W
    assert left_pad_interval[3] == "+"
    assert left_pad_interval[4] == "ALL"
    assert right_pad_interval[0] == "chr1"
    assert right_pad_interval[1] == "0"
    assert right_pad_interval[2] == TABLE_W
    assert right_pad_interval[3] == "+"
    assert right_pad_interval[4] == "ALL"

    # Verify interval properties
    assert left_interval[0] == "chr1"
    assert int(left_interval[1]) == 0
    assert int(left_interval[2]) == int(TABLE_W) // 2
    assert left_interval[3] == "+"
    assert left_interval[4] == "ALL"
    assert right_interval[0] == "chr1"
    assert int(right_interval[1]) == int(TABLE_W) // 2
    assert right_interval[2] == TABLE_W
    assert right_interval[3] == "+"
    assert right_interval[4] == "ALL"


def test_parallel_omics_loading():
    """Test that parallel omics loading works correctly"""
    # Load real intervals and features
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    data_path = os.path.join(project_root, "data/test_genome/SupportFiles")
    features = load(os.path.join(data_path, "target_features.pkl"))

    # Create dataset
    dataset = RandomEmbeddingDataset(
        org="test_genome",
        features=features,
        pad_left_intervals=np.array([
            ["chr1", "0", TABLE_W, "+", "ALL"],
            ["chr1", "0", TABLE_W, "-", "ALL"],
        ]),
        pad_right_intervals=np.array([
            ["chr1", "0", TABLE_W, "+", "ALL"],
            ["chr1", "0", TABLE_W, "-", "ALL"],
        ]),
        interval_types=torch.tensor([[1], [2]]),
        left_intervals=np.array([
            ["chr1", "0", str(int(TABLE_W) // 4), "+", "ALL"],
            ["chr1", "0", str(int(TABLE_W) // 4), "-", "ALL"],
        ]),
        right_intervals=np.array([
            ["chr1", str(int(TABLE_W) - int(TABLE_W) // 4), str(int(TABLE_W)), "+", "ALL"],
            ["chr1", str(int(TABLE_W) - int(TABLE_W) // 4), str(int(TABLE_W)), "-", "ALL"],
        ]),
        token_len=4,
        table_seq_len=int(TABLE_W),
    )

    # Get the first item of the dataset
    (
        left_DNA_tokens, right_DNA_tokens,
        left_DNA_ids, right_DNA_ids,
        left_feature_matr, right_feature_matr,
        left_is_feature_available, right_is_feature_available,
        left_interval, right_interval,
        left_pad_interval, right_pad_interval,
        interval_type
    ) = dataset[0]

    # Get the second item of the dataset
    (
        left_DNA_tokens_rev, right_DNA_tokens_rev,
        left_DNA_ids_rev, right_DNA_ids_rev,
        left_feature_matr_rev, right_feature_matr_rev,
        left_is_feature_available_rev, right_is_feature_available_rev,
        left_interval_rev, right_interval_rev,
        left_pad_interval_rev, right_pad_interval_rev,
        interval_type_rev
    ) = dataset[1]


    # Check that the DNA tokens are reversed between intervals
    assert "".join([token[0] for token in left_DNA_tokens]) == "".join([COMPLEMENT[token[0]] for token in left_DNA_tokens_rev])[::-1]
    assert "".join([token[0] for token in right_DNA_tokens]) == "".join([COMPLEMENT[token[0]] for token in right_DNA_tokens_rev])[::-1]
    
    # Check that the feature matrices are reversed between intervals
    assert np.allclose(np.asarray(left_feature_matr.to_dense().numpy()), np.asarray(left_feature_matr_rev.to_dense().numpy())[::-1])
    assert np.allclose(np.asarray(right_feature_matr.to_dense().numpy()), np.asarray(right_feature_matr_rev.to_dense().numpy())[::-1])
 