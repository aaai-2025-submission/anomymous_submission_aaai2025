import numpy as np
import pandas as pd
import torch
from math import ceil, floor
from joblib import load
from itertools import product
import os
COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C", "N": "N"}


def reverse_complement(dna_sequence):
    reverse_complement_sequence = "".join(COMPLEMENT[base] for base in reversed(dna_sequence))
    return reverse_complement_sequence

def complement(dna_sequence):
    return "".join(COMPLEMENT[base] for base in dna_sequence)


def table_to_sparse(table, begin, end, ids_table):
    start_positions = table.Start.values
    end_positions = table.End.values
    values = np.clip(table.Name.values / 1000, 0, 1)
    inds = table.feature_name.apply(ids_table.get).values

    lengths = end_positions - start_positions
    lengths_cumsum = np.concatenate(([0], np.cumsum(lengths)))

    repeated_values = np.repeat(values, lengths)
    repeated_inds_y = np.repeat(inds, lengths)
    repeated_inds_x = np.repeat(start_positions - begin, lengths) + (
        np.arange(lengths_cumsum[-1]) - np.repeat(lengths_cumsum[:-1], lengths)
    )

    valid_points = (repeated_inds_x >= 0) & (repeated_inds_x < end - begin)

    return (
        repeated_inds_x[valid_points],
        repeated_inds_y[valid_points],
        repeated_values[valid_points],
    )


def get_chunk_ranges(begin, end, table_seq_len, dna_lens, org, chrom):
    """
    Get all chunk ranges that an interval spans.
    
    Returns:
        List of tuples: [(begin_w1, end_w1), (begin_w2, end_w2), ...]
    """
    begin_w = floor(begin / table_seq_len) * table_seq_len
    end_w = ceil(end / table_seq_len) * table_seq_len
    
    # Handle case where end_w exceeds chromosome length
    max_chrom_len = dna_lens[org][chrom]
    if end_w > max_chrom_len:
        end_w = max_chrom_len
        begin_w = max(max_chrom_len - table_seq_len, 0)
    
    chunks = []
    current_begin = begin_w
    
    while current_begin < end_w:
        current_end = min(current_begin + table_seq_len, end_w)
        chunks.append((current_begin, current_end))
        current_begin = current_end
    
    return chunks


def load_dna_sequence(org, chrom, chunks, begin, end):
    """
    Load DNA sequence from multiple chunks.
    
    Returns:
        str: Combined DNA sequence for the interval
    """
    dna_seq = ""
    
    for chunk_begin, chunk_end in chunks:
        with open(f"data/{org}/Subtables/dna/{chrom}/{chunk_begin}_{chunk_end}.txt", "r") as file:
            chunk_seq = file.read()
            
            # Calculate relative positions within this chunk
            rel_begin = max(0, begin - chunk_begin)
            rel_end = min(len(chunk_seq), end - chunk_begin)
            
            if rel_begin < rel_end:
                dna_seq += chunk_seq[rel_begin:rel_end]
    
    return dna_seq


def load_feature_tables(org, tissue, chrom, chunks):
    """
    Load and combine feature tables from multiple chunks.
    
    Returns:
        pd.DataFrame: Combined feature table with columns: Chromosome, Start, End, feature_name
    """
    tables = []
    
    for chunk_begin, chunk_end in chunks:
        if os.path.exists(f"data/{org}/Subtables/omics/{tissue}/{chrom}/{chunk_begin}_{chunk_end}.pkl"):
            table = pd.read_pickle(f"data/{org}/Subtables/omics/{tissue}/{chrom}/{chunk_begin}_{chunk_end}.pkl")
            if table.shape[0] > 0:
                tables.append(table)
        else:
            tables.append(pd.DataFrame([], columns=["Chromosome", "Start", "End", "feature_name"]))
    
    if not tables:
        return pd.DataFrame()
    
    return pd.concat(tables, ignore_index=True)


def create_dna_tokens(dna_seq, token_len, dna_w_to_i):
    """
    Create DNA tokens and IDs from sequence.
    
    Returns:
        tuple: (DNA_tokens, DNA_ids)
    """
    dna_seq = dna_seq + "N" * (token_len - 1)
    dna_tokens = [
        dna_seq[i : i + token_len] for i in range(len(dna_seq) - token_len + 1)
    ]
    dna_ids = torch.LongTensor([dna_w_to_i.get(word, 0) for word in dna_tokens])
    return dna_tokens, dna_ids


def create_feature_matrix(table, begin, end, features, strand, chunks):
    """
    Create sparse feature matrix from table data.
    
    Returns:
        torch.sparse.FloatTensor: Feature matrix
    """
    tar_height = int(2 ** np.ceil(np.log2(len(features))))
    ids_table = {feu: i for i, feu in enumerate(features)}
    if table.shape[0] == 0:
        feature_matr = torch.sparse_coo_tensor(
            torch.LongTensor(np.vstack(([], []))),
            torch.FloatTensor([]),
            torch.Size((end - begin, tar_height)),
        )
    else:
        # For multi-chunk case, we need to adjust coordinates properly
        # The table contains data from multiple chunks, so we need to handle the coordinate transformation
        all_x_ids = []
        all_y_ids = []
        all_vals = []
        
        # Process each chunk's data
        for chunk_begin, chunk_end in chunks:
            # Filter table data for this chunk
            chunk_table = table[
                (table['Start'] >= chunk_begin) & 
                (table['Start'] < chunk_end) &
                (table['feature_name'].isin(features))
            ].copy()
            
            if chunk_table.shape[0] > 0:
                # Get sparse representation for this chunk
                x_ids_w, y_ids_w, vals_w = table_to_sparse(chunk_table, chunk_begin, chunk_end, ids_table)
                
                # Filter to interval bounds and adjust coordinates
                interval_start_in_chunk = max(0, begin - chunk_begin)
                interval_end_in_chunk = min(chunk_end - chunk_begin, end - chunk_begin)
                
                # Filter points within the actual interval
                valid_mask = (x_ids_w >= interval_start_in_chunk) & (x_ids_w < interval_end_in_chunk)
                
                if valid_mask.any():
                    # Adjust x coordinates to be relative to the full interval start
                    x_ids_adjusted = x_ids_w[valid_mask] + (chunk_begin - begin)
                    y_ids_chunk = y_ids_w[valid_mask]
                    vals_chunk = vals_w[valid_mask]
                    
                    # Only keep points that fall within our target interval
                    final_mask = (x_ids_adjusted >= 0) & (x_ids_adjusted < end - begin)
                    
                    if final_mask.any():
                        all_x_ids.extend(x_ids_adjusted[final_mask])
                        all_y_ids.extend(y_ids_chunk[final_mask])
                        all_vals.extend(vals_chunk[final_mask])
        
        if len(all_x_ids) == 0:
            feature_matr = torch.sparse_coo_tensor(
                torch.LongTensor(np.vstack(([], []))),
                torch.FloatTensor([]),
                torch.Size((end - begin, tar_height)),
            )
        else:
            x_ids = np.array(all_x_ids)
            y_ids = np.array(all_y_ids)
            vals = np.array(all_vals)
            if strand == "+":
                feature_matr = torch.sparse_coo_tensor(
                    torch.LongTensor(np.vstack((x_ids, y_ids))),
                    torch.FloatTensor(vals),
                    torch.Size((end - begin, tar_height)),
                )
            else:
                x_ids_rev = (end - begin) - x_ids - 1
                feature_matr = torch.sparse_coo_tensor(
                    torch.LongTensor(np.vstack((x_ids_rev, y_ids))),
                    torch.FloatTensor(vals),
                    torch.Size((end - begin, tar_height)),
                )
    
    return feature_matr


def create_dna_vocab(token_len):
    """
    Create DNA word to index mapping.
    
    Returns:
        dict: Mapping from DNA words to indices
    """
    return {
        word: i
        for i, word in enumerate(
            ["<PAD>", "ukn"] + ["".join(i) for i in product(*(token_len * ["ACTG"]))]
        )
    }
