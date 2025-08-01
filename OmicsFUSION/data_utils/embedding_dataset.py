from itertools import product
from math import ceil, floor

import numpy as np
import pandas as pd
import torch
from joblib import load
from torch.utils import data

# Local imports
from ..config import UKN_TOKEN, dna_lens
from .utils import (
    reverse_complement, 
    get_chunk_ranges, 
    load_dna_sequence, 
    load_feature_tables,
    create_dna_tokens,
    create_feature_matrix,
    create_dna_vocab
)


class RandomEmbeddingDataset(data.Dataset):
    def __init__(
        self,
        org,
        features,
        left_intervals,
        pad_left_intervals,
        right_intervals,
        pad_right_intervals,
        interval_types,
        token_len,
        table_seq_len,
    ):
        self.org = org
        self.token_len = token_len
        self.features = features  # List
        self.left_intervals = left_intervals  # List
        self.pad_left_intervals = pad_left_intervals  # List
        self.right_intervals = right_intervals  # List
        self.pad_right_intervals = pad_right_intervals  # List
        self.interval_types = interval_types  # List
        self.DNA_w_to_i = create_dna_vocab(token_len)
        self.table_seq_len = table_seq_len

    def __len__(self):
        return len(self.left_intervals)

    def _get_interval_data(self, interval):
        """
        Get the interval data for a given interval.
        """
        chrom = interval[0]
        begin = int(interval[1])
        end = int(interval[2])
        strand = interval[3]
        tissue = interval[4]   
        
        # Get all chunks that this interval spans
        chunks = get_chunk_ranges(begin, end, self.table_seq_len, dna_lens, self.org, chrom)

        # DNA part
        DNA_seq = load_dna_sequence(self.org, chrom, chunks, begin, end)
        if strand == "-":
            DNA_seq = reverse_complement(DNA_seq)
        
        DNA_tokens, DNA_ids = create_dna_tokens(DNA_seq, self.token_len, self.DNA_w_to_i)

        # FEATURES PART
        table = load_feature_tables(self.org, tissue, chrom, chunks)
        feature_matr = create_feature_matrix(table, begin, end, self.features, strand, chunks)

        # IS FEATURE AVAILABLE
        feature_list = set(load(f"data/{self.org}/Subtables/avl/{tissue}.pkl"))
        tar_height = int(2 ** np.ceil(np.log2(len(self.features))))
        is_feature_available = torch.BoolTensor(
            [i in feature_list for i in self.features] + [False] * (tar_height - len(self.features))
        )

        return (
            DNA_tokens,
            DNA_ids,
            feature_matr,
            is_feature_available,
            interval
        )

    def __getitem__(self, index):
        """
        Returns:
            left_DNA_tokens: List[str]
            right_DNA_tokens: List[str]
            left_DNA_ids: torch.Tensor
            right_DNA_ids: torch.Tensor
            left_feature_matr: torch.SparseTensor
            right_feature_matr: torch.SparseTensor
            left_is_feature_available: torch.BoolTensor
            right_is_feature_available: torch.BoolTensor
            left_interval: np.ndarray[str, int, int, str, str]
            right_interval: np.ndarray[str, int, int, str, str]
            pad_left_interval: np.ndarray[str, int, int, str, str]
            pad_right_interval: np.ndarray[str, int, int, str, str] 
            interval_type: int
        """
        # Get pre-generated intervals and type
        pad_left_interval = self.pad_left_intervals[index]
        pad_right_interval = self.pad_right_intervals[index]
        interval_type = torch.tensor([self.interval_types[index]], dtype=torch.long)
        left_interval = self.left_intervals[index]
        right_interval = self.right_intervals[index]

        # Get interval data for padded intervals
        left_DNA_tokens, left_DNA_ids, left_feature_matr, left_is_feature_available, _ = self._get_interval_data(pad_left_interval)
        right_DNA_tokens, right_DNA_ids, right_feature_matr, right_is_feature_available, _ = self._get_interval_data(pad_right_interval)


        return (
            left_DNA_tokens, right_DNA_tokens,
            left_DNA_ids, right_DNA_ids,
            left_feature_matr, right_feature_matr,
            left_is_feature_available, right_is_feature_available,
            left_interval, right_interval,
            pad_left_interval, pad_right_interval,
            interval_type
        )
