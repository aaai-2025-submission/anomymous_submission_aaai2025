import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from joblib import load

from src.config import HYPERPARAMETERS
from src.data_utils import RandomEmbeddingDataset, reverse_complement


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
        left_intervals=left_sub_intervals,
        pad_left_intervals=test_intervals,
        right_intervals=right_sub_intervals,
        pad_right_intervals=test_intervals,
        interval_types=interval_types,
        token_len=4,
        table_seq_len=HYPERPARAMETERS["window_sizes"]["test"]["W"],
    )

    # Get items for both intervals
    item0 = dataset[0]  # Positive strand
    item1 = dataset[1]  # Negative strand

    (
        left_DNA_tokens0, right_DNA_tokens0,
        left_DNA_ids0, right_DNA_ids0,
        left_feature_matr0, right_feature_matr0,
        left_is_feature_available0, right_is_feature_available0,
        left_interval0, right_interval0,
        left_pad_interval0, right_pad_interval0,
        interval_type0
    ) = item0
    (
        left_DNA_tokens1, right_DNA_tokens1,
        left_DNA_ids1, right_DNA_ids1,
        left_feature_matr1, right_feature_matr1,
        left_is_feature_available1, right_is_feature_available1,
        left_interval1, right_interval1,
        left_pad_interval1, right_pad_interval1,
        interval_type1
    ) = item1

    # Test DNA sequence properties
    assert len(left_DNA_tokens0) > 0
    assert all(len(token) == 4 for token in left_DNA_tokens0)
    assert all(all(base in "ATCGN" for base in token) for token in left_DNA_tokens0)
    assert len(right_DNA_tokens0) > 0
    assert all(len(token) == 4 for token in right_DNA_tokens0)
    assert all(all(base in "ATCGN" for base in token) for token in right_DNA_tokens0)

    # Test feature matrix properties
    assert left_feature_matr0.is_sparse
    assert left_feature_matr0.shape[0] == int(left_pad_interval0[2]) - int(left_pad_interval0[1])
    assert left_feature_matr0.shape[1] == 2 ** np.ceil(np.log2(len(features)))
    left_feature_matr0 = left_feature_matr0.coalesce()  # Coalesce the sparse tensor
    assert torch.all(left_feature_matr0.values() >= 0) and torch.all(left_feature_matr0.values() <= 1)

    # Test feature availability
    assert left_is_feature_available0.shape[0] == 2 ** np.ceil(np.log2(len(features)))
    assert torch.all(left_is_feature_available0[: len(features)])  # Available features should be True

    # Test interval properties
    assert left_pad_interval0[0] == test_intervals[0][0]  # Chromosome
    assert int(left_pad_interval0[1]) == int(test_intervals[0][1])  # Start
    assert int(left_pad_interval0[2]) == int(test_intervals[0][2])  # End
    assert left_pad_interval0[3] == test_intervals[0][3]  # Strand
    assert left_pad_interval0[4] == test_intervals[0][4]  # Tissue

    # Test that DNA sequences are reversed between intervals
    assert right_DNA_tokens1[0] == reverse_complement(left_DNA_tokens0[0])

    # Test that feature matrices are reversed between intervals
    left_feature_matr0 = left_feature_matr0.coalesce()
    right_feature_matr1 = right_feature_matr1.coalesce()

    # Convert sparse tensors to dense for comparison
    dense_matr0 = left_feature_matr0.to_dense()
    dense_matr1 = right_feature_matr1.to_dense()

    # Check that the feature matrices are reversed
    assert torch.allclose(dense_matr0.flip(0), dense_matr1)


def test_random_embedding_dataset_matches_omics():
    """Test that RandomEmbeddingDataset produces DNA sequences and matrices matching OMICS data"""
    # Load real intervals and features
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    data_path = os.path.join(project_root, "data/test_genome/SupportFiles")
    features = load(os.path.join(data_path, "target_features.pkl"))

    table_seq_len = HYPERPARAMETERS["window_sizes"]["test"]["W"]

    # Create dataset
    dataset = RandomEmbeddingDataset(
        org="test_genome",
        features=features,
        pad_left_intervals=np.array([
            ["chr1", "0", table_seq_len, "+", "ALL"],
            ["chr1", "0", table_seq_len, "-", "ALL"],
            ]),
        pad_right_intervals=np.array([
            ["chr1", "0", table_seq_len, "+", "ALL"],
            ["chr1", "0", table_seq_len, "-", "ALL"],
        ]),
        left_intervals=np.array([
            ["chr1", "0", str(int(table_seq_len) // 2), "+", "ALL"],
            ["chr1", str(int(table_seq_len) // 2), table_seq_len, "-", "ALL"],
        ]),
        right_intervals=np.array([
            ["chr1", str(int(table_seq_len) // 2), table_seq_len, "+", "ALL"],
            ["chr1", str(int(table_seq_len) // 2), table_seq_len, "-", "ALL"],
        ]),
        interval_types=torch.tensor([[1], [1]]),
        token_len=4,
        table_seq_len=table_seq_len,
    )

    # Get items for both intervals
    item0 = dataset[0]  # Positive strand
    item1 = dataset[1]  # Negative strand

    (
        left_DNA_tokens0, right_DNA_tokens0,
        left_DNA_ids0, right_DNA_ids0,
        left_feature_matr0, right_feature_matr0,
        left_is_feature_available0, right_is_feature_available0,
        left_interval0, right_interval0,
        left_pad_interval0, right_pad_interval0,
        interval_type0
    ) = item0
    (
        left_DNA_tokens1, right_DNA_tokens1,
        left_DNA_ids1, right_DNA_ids1,
        left_feature_matr1, right_feature_matr1,
        left_is_feature_available1, right_is_feature_available1,
        left_interval1, right_interval1,
        left_pad_interval1, right_pad_interval1,
        interval_type1
    ) = item1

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

    bed_matrix = sparse.lil_matrix((int(table_seq_len), len(features)))

    # Process each BED file
    for bed_file in omics_files:
        bed_path = os.path.join(omics_dir, bed_file)
        bed_data = pd.read_csv(
            bed_path, sep="\t", header=None, names=["Chromosome", "Start", "End", "Score"]
        )
        # Filter for chr1 and our interval
        bed_data = bed_data[
            (bed_data["Chromosome"] == "chr1")
            & (bed_data["Start"] <= int(table_seq_len))
        ]
        # Add features to the matrix
        for _, row in bed_data.iterrows():
            feature_name = bed_file.split("/")[2].split(".")[1]
            if feature_name in features:
                feature_idx = features.index(feature_name)
                start = row["Start"]
                end = row["End"]
                bed_matrix[start:end, feature_idx] = row["Score"] / 1000
    # Convert to COO format for comparison
    bed_matrix = np.asarray(bed_matrix.toarray()).astype(np.float32)

    # Convert dataset's feature matrix to COO format
    feature_matr = np.asarray(left_feature_matr0.to_dense().numpy()).astype(np.float32)

    # Convert both to dense for detailed comparison
    bed_dense = bed_matrix
    feature_dense = feature_matr

    # Compare the matrices element by element
    assert np.allclose(bed_dense, feature_dense[:, : len(features)], rtol=1e-5, atol=1e-5)

    # Verify DNA sequence properties
    assert len(left_DNA_tokens0) == int(table_seq_len)
    assert all(len(token) == 4 for token in left_DNA_tokens0)
    assert all(all(base in "ATCGN" for base in token) for token in left_DNA_tokens0)

    # Verify interval properties match
    assert left_pad_interval0[0] == "chr1"
    assert int(left_pad_interval0[1]) == 0
    assert int(left_pad_interval0[2]) == int(table_seq_len)
    assert left_pad_interval0[3] == "+"
    assert left_pad_interval0[4] == "ALL"

    # Verify padded interval properties
    assert left_interval0[0] == "chr1"
    assert int(left_interval0[1]) == 0
    assert int(left_interval0[2]) == int(table_seq_len) // 2
    assert right_interval0[0] == "chr1"
    assert int(right_interval0[1]) == int(table_seq_len) // 2
    assert int(right_interval0[2]) == int(table_seq_len)
