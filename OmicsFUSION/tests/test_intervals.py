import numpy as np
import pandas as pd
import pytest

from src.data_utils import RandomOmicsDNADataModule


@pytest.fixture
def data_module():
    """Fixture to provide data module for tests."""
    return RandomOmicsDNADataModule(
        org="hg38", att_seq_len=8192, table_seq_len=65536, embedding_window=1000, tissues=["ALL"]
    )


class TestIntervalGeneration:
    def test_generate_random_intervals_basic(self, data_module):
        """Test basic functionality of _generate_random_intervals."""
        num_intervals = 10
        (
            left_intervals, pad_left_intervals, 
            right_intervals, pad_right_intervals, 
            interval_types
        ) = data_module._generate_random_intervals(
            num_intervals, seed=42
        )
        # Check shapes
        assert left_intervals.shape == (num_intervals, 5)
        assert right_intervals.shape == (num_intervals, 5)
        assert pad_left_intervals.shape == (num_intervals, 5)
        assert pad_right_intervals.shape == (num_intervals, 5)
        assert len(interval_types) == num_intervals

        # Check interval types
        valid_types = {1, 2, 3, 4}
        assert all(t in valid_types for t in interval_types)

        # Check strands
        assert all(strand in {"+", "-"} for strand in np.concatenate([left_intervals[:, 3], right_intervals[:, 3]]))

        # Check tissues
        assert all(tissue == "ALL" for tissue in np.concatenate([left_intervals[:, 4], right_intervals[:, 4]]))

    def test_generate_random_intervals_with_blacklist(self, data_module):
        """Test interval generation with blacklist."""
        num_intervals = 10
        blacklist = pd.DataFrame(
            {"chromosome": ["chr1", "chr2"], "begin": [1000, 2000], "end": [2000, 3000]}
        )
        data_module.blacklist = blacklist
        (
            left_intervals, pad_left_intervals, 
            right_intervals, pad_right_intervals, 
            interval_types
        ) = data_module._generate_random_intervals(
            num_intervals, seed=42
        )

        # Check that no intervals overlap with blacklist
        for interval in np.concatenate([left_intervals, right_intervals]):
            chrom, start, end = interval[0], int(interval[1]), int(interval[2])
            blacklist_chrom = blacklist[blacklist["chromosome"] == chrom]
            for _, black in blacklist_chrom.iterrows():
                assert not (
                    start <= black["end"] and end >= black["begin"]
                ), f"Interval {interval} overlaps with blacklist {black}"

    def test_generate_overlapping_intervals(self, data_module):
        """Test generation of overlapping intervals."""
        test_intervals = np.array(
            [["chr1", 1000, 2000, "+", "ALL"], ["chr2", 2000, 3000, "-", "ALL"]]
        )

        left_sub, right_sub = data_module._generate_overlapping_intervals(test_intervals)

        # Check shapes
        assert left_sub.shape == (2, 5)
        assert right_sub.shape == (2, 5)

        # Check overlap for each pair
        for i in range(len(test_intervals)):
            left_start, left_end = int(left_sub[i, 1]), int(left_sub[i, 2])
            right_start, right_end = int(right_sub[i, 1]), int(right_sub[i, 2])

            # Check overlap
            assert left_end > right_start, "Intervals should overlap"

            # Check lengths
            total_length = int(test_intervals[i, 2]) - int(test_intervals[i, 1])
            left_length = left_end - left_start
            right_length = right_end - right_start

            assert left_length >= total_length // 4
            assert right_length >= total_length // 4

    def test_generate_adjacent_intervals(self, data_module):
        """Test generation of adjacent intervals."""
        test_intervals = np.array(
            [["chr1", 1000, 2000, "+", "ALL"], ["chr2", 2000, 3000, "-", "ALL"]]
        )

        left_sub, right_sub = data_module._generate_adjacent_intervals(test_intervals)

        # Check shapes
        assert left_sub.shape == (2, 5)
        assert right_sub.shape == (2, 5)

        # Check adjacency for each pair
        for i in range(len(test_intervals)):
            left_end = int(left_sub[i, 2])
            right_start = int(right_sub[i, 1])

            # Check that intervals touch
            assert left_end == right_start, "Intervals should touch"

            # Check that they don't overlap
            assert int(left_sub[i, 1]) < left_end
            assert right_start < int(right_sub[i, 2])

    def test_generate_nested_intervals(self, data_module):
        """Test generation of nested intervals."""
        test_intervals = np.array(
            [["chr1", 1000, 2000, "+", "ALL"], ["chr2", 2000, 3000, "-", "ALL"]]
        )

        outer, inner = data_module._generate_nested_intervals(test_intervals)

        # Check shapes
        assert outer.shape == (2, 5)
        assert inner.shape == (2, 5)

        # Check nesting for each pair
        for i in range(len(test_intervals)):
            outer_start, outer_end = int(outer[i, 1]), int(outer[i, 2])
            inner_start, inner_end = int(inner[i, 1]), int(inner[i, 2])

            # Check that inner is contained within outer
            assert inner_start >= outer_start
            assert inner_end <= outer_end

            # Check lengths
            outer_length = outer_end - outer_start
            inner_length = inner_end - inner_start

            assert inner_length >= outer_length // 10
            assert inner_length <= 3 * outer_length // 4
