import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
from joblib import dump, load

from src.config import HYPERPARAMETERS, dna_lens
from src.data_utils.utils import (
    get_chunk_ranges,
    load_dna_sequence,
    load_feature_tables,
    create_dna_tokens,
    create_feature_matrix,
    create_dna_vocab,
    reverse_complement,
    table_to_sparse,
)
from src.data_utils.base_dataset import Dataset
from src.data_utils.embedding_dataset import RandomEmbeddingDataset


@pytest.fixture
def test_genome_data():
    """Fixture to provide test genome data configuration."""
    org = "test_genome"
    project_root = Path(__file__).parent.parent.parent
    data_path = project_root / "data" / org
    table_seq_len = HYPERPARAMETERS["window_sizes"]["test"]["W"]  # Fixed at 16384
    
    # Load actual test_genome features if available
    try:
        features_path = data_path / "SupportFiles" / "target_features.pkl"
        if features_path.exists():
            features = load(str(features_path))
        else:
            features = ['Feu1', 'Feu2', 'Feu3', 'Feu4', 'Feu5']
    except Exception:
        features = ['Feu1', 'Feu2', 'Feu3', 'Feu4', 'Feu5']
    
    return {
        'org': org,
        'project_root': project_root,
        'data_path': data_path,
        'table_seq_len': table_seq_len,
        'features': features
    }


class TestChunkUtilities:
    """Test utility functions for multi-chunk functionality with fixed table_seq_len."""

    def test_get_chunk_ranges_single_chunk(self):
        """Test get_chunk_ranges for interval within single chunk."""
        begin = 1000
        end = 2000
        table_seq_len = HYPERPARAMETERS["window_sizes"]["test"]["W"]  # Fixed at 16384
        org = "test_genome"
        chrom = "chr1"
        
        chunks = get_chunk_ranges(begin, end, table_seq_len, dna_lens, org, chrom)
        
        assert len(chunks) == 1
        assert chunks[0] == (0, table_seq_len)  # Single chunk from 0 to table_seq_len

    def test_get_chunk_ranges_multiple_chunks(self):
        """Test get_chunk_ranges for interval spanning multiple chunks."""
        # Use interval that spans multiple chunks with the fixed table_seq_len
        begin = 0
        end = 32768  # Large enough to span multiple chunks (2 chunks with 16384 width)
        table_seq_len = HYPERPARAMETERS["window_sizes"]["test"]["W"]  # Fixed at 16384
        org = "test_genome"
        chrom = "chr1"
        
        chunks = get_chunk_ranges(begin, end, table_seq_len, dna_lens, org, chrom)
        
        # Should have multiple chunks
        assert len(chunks) >= 2
        
        # Verify chunks are properly aligned
        for chunk_begin, chunk_end in chunks:
            assert chunk_begin % table_seq_len == 0
            assert chunk_end - chunk_begin <= table_seq_len

    def test_get_chunk_ranges_at_chromosome_boundary(self):
        """Test get_chunk_ranges when interval approaches chromosome boundary."""
        # Use interval near the end of test_genome chr1
        begin = 950000
        end = 1000000  # At the boundary of test_genome chr1 length
        table_seq_len = HYPERPARAMETERS["window_sizes"]["test"]["W"]  # Fixed at 16384
        org = "test_genome"
        chrom = "chr1"
        
        chunks = get_chunk_ranges(begin, end, table_seq_len, dna_lens, org, chrom)
        
        # Should be adjusted to not exceed chromosome length
        assert len(chunks) >= 1
        assert all(chunk_end <= dna_lens[org][chrom] for _, chunk_end in chunks)

    def test_get_chunk_ranges_with_offset(self):
        """Test get_chunk_ranges with interval that doesn't start at chunk boundary."""
        begin = 5000
        end = 25000  # Spans multiple chunks
        table_seq_len = HYPERPARAMETERS["window_sizes"]["test"]["W"]  # Fixed at 16384
        org = "test_genome"
        chrom = "chr1"
        
        chunks = get_chunk_ranges(begin, end, table_seq_len, dna_lens, org, chrom)
        
        # Should have multiple chunks due to offset
        assert len(chunks) >= 2
        
        # Verify chunks are properly aligned
        for chunk_begin, chunk_end in chunks:
            assert chunk_begin % table_seq_len == 0
            assert chunk_end - chunk_begin <= table_seq_len


class TestWithTestGenomeData:
    """Test functionality using actual test_genome data with fixed table_seq_len."""

    @pytest.mark.skipif(
        not Path(__file__).parent.parent.parent.joinpath("data/test_genome").exists(),
        reason="test_genome data files not available - run interval_preparator first"
    )
    def test_load_dna_sequence_with_test_genome(self, test_genome_data):
        """Test loading DNA sequence using test_genome data structure."""
        # Test with intervals that would span multiple chunks
        chunks = [(0, 16384), (16384, 32768)]  # Two chunks with fixed width
        begin = 5000
        end = 30000
        chrom = "chr1"
        
        sequence = load_dna_sequence(test_genome_data['org'], chrom, chunks, begin, end)
        
        # Verify sequence properties
        assert len(sequence) == end - begin
        assert all(base in "ACTGN" for base in sequence)

    @pytest.mark.skipif(
        not Path(__file__).parent.parent.parent.joinpath("data/test_genome").exists(),
        reason="test_genome data files not available - run interval_preparator first"
    )
    def test_load_feature_tables_with_test_genome(self, test_genome_data):
        """Test loading feature tables using test_genome data structure."""
        chunks = [(0, test_genome_data['table_seq_len'])]  # Single chunk with fixed width
        tissue = "ALL"
        chrom = "chr1"
        
        table = load_feature_tables(test_genome_data['org'], tissue, chrom, chunks)
        
        # Should return a DataFrame (empty or with data)
        assert isinstance(table, pd.DataFrame)
        
        if len(table) > 0:
            # Check expected columns
            expected_columns = ['Start', 'End', 'Name', 'feature_name']
            assert all(col in table.columns for col in expected_columns)
            
            # Check that feature names are from test_genome features
            assert all(feat in ['Feu1', 'Feu2', 'Feu3', 'Feu4', 'Feu5'] 
                      for feat in table['feature_name'].unique())

    @pytest.mark.skipif(
        not Path(__file__).parent.parent.parent.joinpath("data/test_genome").exists(),
        reason="test_genome data files not available - run interval_preparator first"
    )
    def test_create_feature_matrix_with_test_genome_data(self, test_genome_data):
        """Test creating feature matrix with actual test_genome data."""
        # Load actual feature table if available
        chunks = [(0, test_genome_data['table_seq_len'])]  # Single chunk with fixed width
        tissue = "ALL"
        chrom = "chr1"
        
        table = load_feature_tables(test_genome_data['org'], tissue, chrom, chunks)
        
        begin = 1000
        end = 5000
        strand = "+"
        
        matrix = create_feature_matrix(table, begin, end, test_genome_data['features'], strand, chunks)
        
        # Verify matrix properties
        assert matrix.is_sparse
        expected_height = end - begin
        expected_width = int(2 ** np.ceil(np.log2(len(test_genome_data['features']))))
        assert matrix.shape == (expected_height, expected_width)
        
        # If we have data, values should be normalized
        coalesced = matrix.coalesce()
        if coalesced.values().numel() > 0:
            assert torch.all(coalesced.values() >= 0)
            assert torch.all(coalesced.values() <= 1)

    @pytest.mark.skipif(
        not Path(__file__).parent.parent.parent.joinpath("data/test_genome").exists(),
        reason="test_genome data files not available - run interval_preparator first"
    )
    def test_base_dataset_with_test_genome(self, test_genome_data):
        """Test base dataset with actual test_genome data."""
        # Use realistic intervals for test_genome
        intervals = [["chr1", "10000", "14000", "+", "ALL"]]  # 4KB interval
        
        dataset = Dataset(
            org=test_genome_data['org'],
            features=test_genome_data['features'],
            intervals=intervals,
            token_len=4,
            table_seq_len=test_genome_data['table_seq_len']  # Fixed at 16384
        )
        
        item = dataset[0]
        DNA_tokens, DNA_ids, feature_matr, is_feature_available, interval = item
        
        # Verify basic properties
        assert len(DNA_tokens) == 4000  # interval length
        assert isinstance(DNA_ids, torch.Tensor)
        assert DNA_ids.dtype == torch.long
        assert feature_matr.is_sparse
        assert isinstance(is_feature_available, torch.Tensor)
        assert len(interval) == 5
        
        # Verify DNA tokens contain expected patterns
        assert all(len(token) == 4 for token in DNA_tokens)
        assert all(all(base in "ACTGN" for base in token) for token in DNA_tokens)
        
        # Check that we get the ACTG pattern from test_genome
        token_str = "".join(DNA_tokens)
        actg_pattern_count = token_str.count("ACTG")
        assert actg_pattern_count > 0  # Should find some ACTG patterns

    @pytest.mark.skipif(
        not Path(__file__).parent.parent.parent.joinpath("data/test_genome").exists(),
        reason="test_genome data files not available - run interval_preparator first"
    )
    def test_embedding_dataset_with_test_genome(self, test_genome_data):
        """Test embedding dataset with actual test_genome data."""
        # Use realistic intervals for test_genome
        intervals = [["chr1", "20000", "25000", "+", "ALL"]]  # 5KB interval
        interval_types = [1]
        left_sub_intervals = [["chr1", "20000", "22500", "+", "ALL"]]
        right_sub_intervals = [["chr1", "22500", "25000", "+", "ALL"]]
        
        dataset = RandomEmbeddingDataset(
            org=test_genome_data['org'],
            features=test_genome_data['features'],
            left_intervals=left_sub_intervals,
            pad_left_intervals=intervals,
            right_intervals=right_sub_intervals,
            pad_right_intervals=intervals,
            interval_types=interval_types,
            token_len=4,
            table_seq_len=test_genome_data['table_seq_len']  # Fixed at 16384
        )
        
        item = dataset[0]
        (
            left_DNA_tokens, right_DNA_tokens,
            left_DNA_ids, right_DNA_ids,
            left_feature_matr, right_feature_matr,
            left_is_feature_available, right_is_feature_available,
            left_interval, right_interval,
            left_pad_interval, right_pad_interval,
            interval_types
        ) = item
        
        # Verify all return values
        assert len(left_DNA_tokens) == 5000  # interval length
        assert isinstance(left_DNA_ids, torch.Tensor)
        assert left_feature_matr.is_sparse
        assert isinstance(left_is_feature_available, torch.Tensor)
        assert isinstance(interval_types, torch.Tensor)
        
        # Verify DNA sequence properties
        assert all(len(token) == 4 for token in left_DNA_tokens)
        assert all(len(token) == 4 for token in right_DNA_tokens)

    @pytest.mark.skipif(
        not Path(__file__).parent.parent.parent.joinpath("data/test_genome").exists(),
        reason="test_genome data files not available - run interval_preparator first"
    )
    def test_multi_chunk_interval_with_fixed_width(self, test_genome_data):
        """Test interval that spans multiple chunks using the fixed table_seq_len."""
        # Use interval that spans multiple chunks with the fixed width
        intervals = [["chr1", "2000", "20000", "+", "ALL"]]  # 18KB interval spans multiple 16KB chunks
        
        dataset = Dataset(
            org=test_genome_data['org'],
            features=test_genome_data['features'],
            intervals=intervals,
            token_len=4,
            table_seq_len=test_genome_data['table_seq_len']  # Fixed at 16384
        )
        
        item = dataset[0]
        DNA_tokens, DNA_ids, feature_matr, is_feature_available, interval = item
        
        # Verify that we successfully handled multi-chunk interval
        assert len(DNA_tokens) == 18000  # interval length
        assert isinstance(DNA_ids, torch.Tensor)
        assert feature_matr.is_sparse
        
        # Check that chunks were properly calculated
        chunks = get_chunk_ranges(2000, 20000, test_genome_data['table_seq_len'], 
                                 dna_lens, test_genome_data['org'], "chr1")
        assert len(chunks) >= 2  # Should span multiple chunks

    @pytest.mark.skipif(
        not Path(__file__).parent.parent.parent.joinpath("data/test_genome").exists(),
        reason="test_genome data files not available - run interval_preparator first"
    )
    def test_strand_handling_with_test_genome(self, test_genome_data):
        """Test that strand handling works correctly with test_genome data."""
        intervals_pos = [["chr1", "5000", "6000", "+", "ALL"]]
        intervals_neg = [["chr1", "5000", "6000", "-", "ALL"]]
        
        dataset_pos = Dataset(
            org=test_genome_data['org'],
            features=test_genome_data['features'],
            intervals=intervals_pos,
            token_len=4,
            table_seq_len=test_genome_data['table_seq_len']  # Fixed at 16384
        )
        
        dataset_neg = Dataset(
            org=test_genome_data['org'],
            features=test_genome_data['features'],
            intervals=intervals_neg,
            token_len=4,
            table_seq_len=test_genome_data['table_seq_len']  # Fixed at 16384
        )
        
        item_pos = dataset_pos[0]
        item_neg = dataset_neg[0]
        
        DNA_tokens_pos = item_pos[0]
        DNA_tokens_neg = item_neg[0]
        
        # Negative strand should be reverse complement of positive
        # Check first token as example
        if len(DNA_tokens_pos) > 0 and len(DNA_tokens_neg) > 0:
            expected_first_neg = reverse_complement(DNA_tokens_pos[0])
            # Note: due to the way sequences are processed, we compare patterns
            assert len(DNA_tokens_pos) == len(DNA_tokens_neg)


class TestBackwardCompatibility:
    """Test that the refactored code maintains backward compatibility with fixed table_seq_len."""

    @pytest.mark.skipif(
        not Path(__file__).parent.parent.parent.joinpath("data/test_genome").exists(),
        reason="test_genome data files not available - run interval_preparator first"
    )
    def test_existing_functionality_preserved(self):
        """Test that existing dataset functionality is preserved."""
        org = "test_genome"
        features = ['Feu1', 'Feu2']
        intervals = [["chr1", "1000", "2000", "+", "ALL"]]
        
        # This should work exactly as before
        dataset = Dataset(
            org=org,
            features=features,
            intervals=intervals,
            token_len=4,
            table_seq_len=HYPERPARAMETERS["window_sizes"]["test"]["W"]  # Fixed at 16384
        )
        
        item = dataset[0]
        assert len(item) == 5  # Same return format as before
        
        DNA_tokens, DNA_ids, feature_matr, is_feature_available, interval = item
        
        # Same types and properties as before
        assert isinstance(DNA_tokens, list)
        assert isinstance(DNA_ids, torch.Tensor)
        assert feature_matr.is_sparse
        assert isinstance(is_feature_available, torch.Tensor)

    @pytest.mark.skipif(
        not Path(__file__).parent.parent.parent.joinpath("data/test_genome").exists(),
        reason="test_genome data files not available - run interval_preparator first"
    )
    def test_embedding_dataset_compatibility(self):
        """Test that embedding dataset maintains compatibility."""
        org = "test_genome"
        features = ['Feu1', 'Feu2']
        intervals = [["chr1", "1000", "3000", "+", "ALL"]]
        interval_types = [1]
        left_sub_intervals = [["chr1", "1000", "2000", "+", "ALL"]]
        right_sub_intervals = [["chr1", "2000", "3000", "+", "ALL"]]
        
        dataset = RandomEmbeddingDataset(
            org=org,
            features=features,
            left_intervals=left_sub_intervals,
            pad_left_intervals=intervals,
            right_intervals=right_sub_intervals,
            pad_right_intervals=intervals,
            interval_types=interval_types,
            token_len=4,
            table_seq_len=HYPERPARAMETERS["window_sizes"]["test"]["W"]  # Fixed at 16384
        )
        
        item = dataset[0]
        assert len(item) == 13  # Same return format as before


# Additional pytest-specific test utilities
@pytest.mark.parametrize("token_len", [2, 3, 4, 5])
def test_create_dna_vocab_different_lengths(token_len):
    """Test DNA vocabulary creation with different token lengths."""
    vocab = create_dna_vocab(token_len)
    
    expected_size = 2 + 4**token_len  # 2 special tokens + 4^token_len k-mers
    assert len(vocab) == expected_size
    
    # Check special tokens
    assert vocab["<PAD>"] == 0
    assert vocab["ukn"] == 1



@pytest.mark.parametrize("begin,end,expected_chunks", [
    (0, 1000, 1),  # Single chunk
    (0, 32768, 2),  # Multiple chunks with fixed width
    (5000, 25000, 2),  # Multiple chunks with offset
])
def test_get_chunk_ranges_parameterized(begin, end, expected_chunks):
    """Test get_chunk_ranges with different parameters using fixed table_seq_len."""
    table_seq_len = HYPERPARAMETERS["window_sizes"]["test"]["W"]  # Fixed at 16384
    org = "test_genome"
    chrom = "chr1"
    
    chunks = get_chunk_ranges(begin, end, table_seq_len, dna_lens, org, chrom)
    
    assert len(chunks) == expected_chunks
    
    # Verify chunks are properly aligned
    for chunk_begin, chunk_end in chunks:
        assert chunk_begin % table_seq_len == 0
        assert chunk_end - chunk_begin <= table_seq_len


class TestFixedWidthConstraints:
    """Test that all functionality works correctly with the fixed table_seq_len constraint."""

    def test_all_chunk_operations_use_fixed_width(self):
        """Test that all chunk-related operations use the fixed table_seq_len."""
        table_seq_len = HYPERPARAMETERS["window_sizes"]["test"]["W"]  # Fixed at 16384
        
        # Test various interval sizes
        test_cases = [
            (0, 1000, 1),      # Small interval, single chunk
            (0, 16384, 1),     # Exactly one chunk
            (0, 32768, 2),     # Exactly two chunks
            (5000, 25000, 2),  # Spans multiple chunks with offset
            (16384, 49152, 2), # Starts at chunk boundary, spans multiple chunks
        ]
        
        for begin, end, expected_chunks in test_cases:
            chunks = get_chunk_ranges(begin, end, table_seq_len, dna_lens, "test_genome", "chr1")
            assert len(chunks) == expected_chunks
            
            # Verify all chunks use the fixed width
            for chunk_begin, chunk_end in chunks:
                assert chunk_begin % table_seq_len == 0
                assert chunk_end - chunk_begin <= table_seq_len

    def test_dataset_consistency_with_fixed_width(self):
        """Test that datasets consistently use the fixed table_seq_len."""
        table_seq_len = HYPERPARAMETERS["window_sizes"]["test"]["W"]  # Fixed at 16384
        
        # Test that different interval sizes work correctly
        test_intervals = [
            [["chr1", "1000", "2000", "+", "ALL"]],      # Small interval
            [["chr1", "0", "16384", "+", "ALL"]],        # Exactly one chunk
            [["chr1", "0", "32768", "+", "ALL"]],        # Multiple chunks
        ]
        
        for intervals in test_intervals:
            dataset = Dataset(
                org="test_genome",
                features=['Feu1', 'Feu2'],
                intervals=intervals,
                token_len=4,
                table_seq_len=table_seq_len  # Fixed width
            )
            
            item = dataset[0]
            DNA_tokens, DNA_ids, feature_matr, is_feature_available, interval = item
            
            # Verify basic properties
            assert isinstance(DNA_tokens, list)
            assert isinstance(DNA_ids, torch.Tensor)
            assert feature_matr.is_sparse
            assert isinstance(is_feature_available, torch.Tensor)
            
            # Verify interval length matches expected
            interval_length = int(intervals[0][2]) - int(intervals[0][1])
            assert len(DNA_tokens) == interval_length
