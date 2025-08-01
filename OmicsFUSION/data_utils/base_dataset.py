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


class Dataset(data.Dataset):
    def __init__(self, org, features, intervals, token_len, table_seq_len):
        self.org = org
        self.token_len = token_len
        self.features = features  # List
        self.intervals = intervals  # List
        self.DNA_w_to_i = create_dna_vocab(token_len)
        self.table_seq_len = table_seq_len

    def __len__(self):
        return len(self.intervals)

    def __getitem__(self, index):
        # Main part
        interval = self.intervals[index]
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

        return DNA_tokens, DNA_ids, feature_matr, is_feature_available, interval
