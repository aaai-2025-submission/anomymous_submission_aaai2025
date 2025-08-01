import lightning as L
import numpy as np
import pandas as pd
import torch
from joblib import load, Parallel, delayed
from torch.utils import data
import os

from ..config import dna_lens
from .embedding_dataset import RandomEmbeddingDataset

from torch.utils.data import Sampler
import math
import torch.distributed as dist
from tqdm import tqdm
class ContrastiveSampler(Sampler):
    """
    Sampler that samples intervals for distributed contrastive training.
    It samples minibatches of intervals in following way:
    - Do not shuffle
    - Repeats intervals if needed to make it evenly divisible by num_replicas
    - Chunks data across replicas
    - Creates a division based on interval types
    - For each interval type 4 we make sure that the previous interval goes together with it
    """
    def __init__(self, dataset, num_replicas=None, rank=None, drop_last=False):

        self.dataset = dataset
        self.interval_types = dataset.interval_types
        self.drop_last = drop_last
        self.num_replicas = num_replicas
        self.rank = rank

        # Create index groups
        indices = list(range(len(self.dataset)))
        grouped_indices = []
        i = 0
        while i < len(indices):
            if i + 1 < len(indices) and self.interval_types[i + 1] == 4:
                grouped_indices.append([indices[i], indices[i+1]])
                i += 2
            else:
                grouped_indices.append([indices[i]])
                i += 1
        
        self.grouped_indices = grouped_indices

    def __iter__(self):
        # Get DDP info at iteration time when it's available
        if self.num_replicas is None:
            if dist.is_available() and dist.is_initialized():
                num_replicas = dist.get_world_size()
            else:
                num_replicas = 1
        else:
            num_replicas = self.num_replicas
            
        if self.rank is None:
            if dist.is_available() and dist.is_initialized():
                rank = dist.get_rank()
            else:
                rank = 0
        else:
            rank = self.rank

        # Pad or drop last groups to make it evenly divisible
        grouped_indices = self.grouped_indices.copy()
        if self.drop_last:
            num_tail_groups = len(grouped_indices) % num_replicas
            if num_tail_groups != 0:
                grouped_indices = grouped_indices[:-num_tail_groups]
        else:
            padding_size = (num_replicas - len(grouped_indices) % num_replicas) % num_replicas
            if padding_size > 0:
                grouped_indices += grouped_indices[:padding_size]

        assert len(grouped_indices) % num_replicas == 0

        # Distribute groups among replicas
        groups_per_replica = len(grouped_indices) // num_replicas
        offset = groups_per_replica * rank
        replica_groups = grouped_indices[offset : offset + groups_per_replica]

        # Flatten groups to get final indices for this replica
        replica_indices = [idx for group in replica_groups for idx in group]
        
        return iter(replica_indices)

    def __len__(self):
        # Get DDP info for length calculation
        if self.num_replicas is None:
            if dist.is_available() and dist.is_initialized():
                num_replicas = dist.get_world_size()
            else:
                num_replicas = 1
        else:
            num_replicas = self.num_replicas
            
        if self.rank is None:
            if dist.is_available() and dist.is_initialized():
                rank = dist.get_rank()
            else:
                rank = 0
        else:
            rank = self.rank

        # Pad or drop last groups to make it evenly divisible
        grouped_indices = self.grouped_indices.copy()
        if self.drop_last:
            num_tail_groups = len(grouped_indices) % num_replicas
            if num_tail_groups != 0:
                grouped_indices = grouped_indices[:-num_tail_groups]
        else:
            padding_size = (num_replicas - len(grouped_indices) % num_replicas) % num_replicas
            if padding_size > 0:
                grouped_indices += grouped_indices[:padding_size]

        # Distribute groups among replicas
        groups_per_replica = len(grouped_indices) // num_replicas
        offset = groups_per_replica * rank
        replica_groups = grouped_indices[offset : offset + groups_per_replica]

        # Flatten groups to get final indices for this replica
        replica_indices = [idx for group in replica_groups for idx in group]
        
        return len(replica_indices)


class RandomOmicsDNADataModule(L.LightningDataModule):
    def __init__(
        self,
        org: str,
        att_seq_len=8192,
        table_seq_len=65536,
        only_one_tissue=False,
        run_attempt=False,
        loader_njobs=1,
        batch_size=4,
        token_len=6,
        train_size=10000,
        test_size=1000,
        val_size=1000,
        test_seed=42,
        tissues=None,
        embedding_window=1024,
        blacklist=None, 
        enable_omics_sampling=False,
        exclude_chrM=True,
        train_df: pd.DataFrame = None,
        val_df: pd.DataFrame = None,
        test_df: pd.DataFrame = None,
    ):
        super().__init__()
        self.org = org
        self.att_seq_len = int(att_seq_len)
        self.table_seq_len = int(table_seq_len)
        self.only_one_tissue = only_one_tissue
        self.run_attempt = run_attempt
        self.batch_size = batch_size
        self.loader_njobs = loader_njobs
        self.token_len = token_len
        self.train_size = train_size
        self.test_size = test_size
        self.val_size = val_size
        self.test_seed = test_seed
        self.tissues = tissues if tissues is not None else ["ALL"]
        self.embedding_window = embedding_window # Maximal length of the interval to embed
        if blacklist is not None:
            self.blacklist = pd.read_csv(blacklist, sep="\t", header=None)
            self.blacklist.columns = ["chromosome", "begin", "end", "reason"]
        else:
            self.blacklist = None
        self.enable_omics_sampling = enable_omics_sampling
        self.exclude_chrM = exclude_chrM
        self.train_df = train_df
        self.val_df = val_df
        self.test_df = test_df

    def collate_fn(self, batch):
        """
        Custom collate function to be used with DataLoader.

        Parameters:
        - batch: list of samples fetched in each batch
        """
        (
            left_DNA_tokens, right_DNA_tokens,
            left_DNA_ids, right_DNA_ids,
            left_feature_matr, right_feature_matr,
            left_is_feature_available, right_is_feature_available,
            left_interval, right_interval,
            left_pad_interval, right_pad_interval,
            interval_types
        ) = zip(*batch)

        left_DNA_ids = torch.stack(left_DNA_ids)
        right_DNA_ids = torch.stack(right_DNA_ids)
        left_feature_matr = torch.stack(left_feature_matr).coalesce()
        right_feature_matr = torch.stack(right_feature_matr).coalesce()
        left_is_feature_available = torch.stack(left_is_feature_available)
        right_is_feature_available = torch.stack(right_is_feature_available)
        left_interval = np.stack(left_interval)
        right_interval = np.stack(right_interval)
        left_pad_interval = np.stack(left_pad_interval)
        right_pad_interval = np.stack(right_pad_interval)
        interval_types = torch.stack(interval_types)

        return (
            left_DNA_tokens, right_DNA_tokens,
            left_DNA_ids, right_DNA_ids,
            left_feature_matr, right_feature_matr,
            left_is_feature_available, right_is_feature_available,
            left_interval, right_interval,
            left_pad_interval, right_pad_interval,
            interval_types,
        )

    @staticmethod
    def _drop_overlaps(A: pd.DataFrame, B: pd.DataFrame) -> pd.DataFrame:
        keep_parts = []

        for chrom, a in A.groupby("chromosome", sort=False):
            b = B[B.chromosome == chrom]
            if b.empty:
                keep_parts.append(a)
                continue

            b_starts = b["begin"].to_numpy().astype(int)
            b_ends = b["end"].to_numpy().astype(int)

            idx = np.searchsorted(b_starts, a["end"].to_numpy().astype(int), side="left") - 1

            no_candidate = idx < 0
            candidate_overlaps = ~no_candidate & (b_ends[idx] > a["begin"].to_numpy().astype(int))

            keep_mask = ~(candidate_overlaps)
            keep_parts.append(a[keep_mask])

        return pd.concat(keep_parts, ignore_index=True)

    def _filter_blacklist_intervals(self, selected_chroms, starts, ends, strands, tissues):
        """
        Filter out intervals that overlap with blacklist regions.
        
        Parameters:
        - selected_chroms: Array of chromosome names
        - starts: Array of start positions
        - ends: Array of end positions
        - strands: Array of strand information
        - tissues: Array of tissue information
        - num_intervals: Number of intervals to return
        
        Returns:
        - intervals: Filtered intervals array
        """
        intervals_df = pd.DataFrame(
            np.column_stack((selected_chroms, starts, ends, strands, tissues)),
            columns=["chromosome", "begin", "end", "strand", "tissue"],
        )
        intervals_df = self._drop_overlaps(intervals_df, self.blacklist)
        return intervals_df.to_numpy()

    def _pad_interval(self, intervals, padding_window):
        """
        Pad intervals to the length of self.embedding_window using vectorized operations.
        For intervals longer than padding_window, select a random subinterval.
        
        Parameters:
        - intervals: numpy array of shape (n_intervals, 5) with columns [chrom, start, end, strand, tissue]
        - padding_window: int, length of the padding window
        
        Returns:
        - padded_intervals: numpy array of shape (n_intervals, 5) with padded intervals
        """
        # Extract components
        chroms = intervals[:, 0]
        starts = intervals[:, 1].astype(int)
        ends = intervals[:, 2].astype(int)
        strands = intervals[:, 3]
        tissues = intervals[:, 4]
        
        # Get DNA lengths for all chromosomes at once
        dna_lengths = np.array([dna_lens[self.org][chrom] for chrom in chroms])
        
        # Calculate current interval lengths
        current_lengths = ends - starts
        
        # Handle intervals longer than padding_window
        long_intervals = current_lengths > padding_window
        if np.any(long_intervals):
            # For long intervals, select random subintervals
            max_start_offset = current_lengths[long_intervals] - padding_window
            random_offsets = np.random.randint(0, max_start_offset + 1)
            starts[long_intervals] = starts[long_intervals] + random_offsets
            ends[long_intervals] = starts[long_intervals] + padding_window
        
        # Calculate padding needed for remaining intervals
        current_lengths = ends - starts
        padding_needed = padding_window - current_lengths
        
        # Only pad intervals that are shorter than padding_window
        short_intervals = padding_needed > 0
        
        if np.any(short_intervals):
            # Calculate new start positions (center the padding)
            padding_half = padding_needed[short_intervals] // 2
            new_starts = np.maximum(0, starts[short_intervals] - padding_half)
            
            # Calculate new end positions
            new_ends = np.minimum(dna_lengths[short_intervals], new_starts + padding_window)
            
            # Adjust starts if we hit chromosome boundaries
            # If we hit the end boundary, shift start left to maintain padding_window length
            boundary_hit = new_ends == dna_lengths[short_intervals]
            if np.any(boundary_hit):
                new_starts[boundary_hit] = np.maximum(0, new_ends[boundary_hit] - padding_window)
            
            # Update the original arrays
            starts[short_intervals] = new_starts
            ends[short_intervals] = new_ends
        
        # Stack back into the original format
        padded_intervals = np.column_stack([chroms, starts, ends, strands, tissues])
        
        return padded_intervals

    def _generate_omics_driven_intervals(
        self, num_intervals, seed=None, exclude_chrM=True,
    ):
        """
        Generate intervals that reflects real omics data.
        Returns:
        - Tuple of:
            - left_intervals: array of [chrom, start, end, strand, tissue]
            - padded_left_intervals: array of [chrom, start, end, strand, tissue] with length self.embedding_window
            - right_intervals: array of [chrom, start, end, strand, tissue]
            - padded_right_intervals: array of [chrom, start, end, strand, tissue] with length self.embedding_window
            - interval_types: array of interval types
        where left_intervals and right_intervals are generated to have small distance between them
        """
        print(f"[OMICS] Starting omics-driven interval generation for {num_intervals} intervals")
        
        # List omics data files 
        bed_files = []
        for root, dirs, files in os.walk(f"data/{self.org}/OMICS"):
            for file in files:
                group, tissue = root.split("/")[-2:]
                if file.endswith(".bed") and tissue in self.tissues:
                    bed_files.append(os.path.join(root, file))

        print(f"[OMICS] Found {len(bed_files)} bed files for tissues: {self.tissues}")

        # Select #num_intervals random files
        selected_files = np.random.choice(bed_files, size=num_intervals, replace=True)
        unique_files, counts = np.unique(selected_files, return_counts=True)

        print(f"[OMICS] Selected {len(unique_files)} unique files")

        # Define a function to process a single file
        def process_file(file_count_tuple):
            file, count = file_count_tuple
            df = pd.read_csv(file, sep="\t", header=None)[[0, 1, 2]] # [chrom, start, end]
            df = df[df[0].isin(dna_lens[self.org].keys())]
            df[3] = np.random.choice(["+", "-"], size=len(df)) # [chrom, start, end, strand]
            df[4] = file.split("/")[-2] # [chrom, start, end, strand, tissue]
            if exclude_chrM and "chrM" in df.iloc[:, 0].unique():
                df = df[df.iloc[:, 0] != "chrM"]
            loc_df = df.loc[
                np.random.choice(df.index.values, size=2*count, replace=True)
            ].to_numpy()
            left_intervals = loc_df[0:2*count:2]
            right_intervals = loc_df[1:2*count:2]
            return left_intervals, right_intervals

        # Process files in parallel
        file_count_tuples = list(zip(unique_files, counts))
        results = Parallel(n_jobs=self.loader_njobs, verbose=1)(
            delayed(process_file)(file_count_tuple) 
            for file_count_tuple in file_count_tuples
        )
        
        # Unpack results
        left_omics_intervals = [result[0] for result in results]
        right_omics_intervals = [result[1] for result in results]
        
        left_intervals = np.vstack(left_omics_intervals)
        right_intervals = np.vstack(right_omics_intervals)
        
        print(f"[OMICS] Generated {len(left_intervals)} left and {len(right_intervals)} right intervals")
        
        # Shuffle the intervals
        shuffle_idx = np.random.permutation(len(left_intervals))
        left_intervals = left_intervals[shuffle_idx]
        right_intervals = right_intervals[shuffle_idx]

        pad_left_intervals = self._pad_interval(left_intervals, self.embedding_window)
        pad_right_intervals = self._pad_interval(right_intervals, self.embedding_window)

        interval_types = np.ones(len(left_intervals))

        print(f"[OMICS] Final output: {len(left_intervals)} intervals with embedding window {self.embedding_window}")

        return (
            left_intervals, pad_left_intervals,
            right_intervals, pad_right_intervals,
            interval_types
        )
                
    def _generate_random_intervals(
        self, num_intervals, seed=None, exclude_chrM=True,
    ):
        """
        Generate random intervals from the genome based on dna_lens using vectorized operations.

        Parameters:
        - num_intervals: Number of intervals to generate
        - seed: Random seed for reproducibility (None for random)
        - exclude_chrM: Whether to exclude mitochondrial chromosome
        - blacklist: Pandas DataFrame of intervals to exclude [chrom, start, end]

        Returns:
        - Tuple of:
            - left_intervals: array of [chrom, start, end, strand, tissue]
            - padded_left_intervals: array of [chrom, start, end, strand, tissue] with length self.embedding_window
            - right_intervals: array of [chrom, start, end, strand, tissue]
            - padded_right_intervals: array of [chrom, start, end, strand, tissue] with length self.embedding_window
            - interval_types: array of interval types
        where left_intervals and right_intervals are generated to have small distance between them
        """
        if seed is not None:
            np.random.seed(seed)

        # Get available chromosomes and their lengths
        chrom_data = dna_lens[self.org].copy()
        if exclude_chrM and "chrM" in chrom_data:
            del chrom_data["chrM"]

        chromosomes = np.array(list(chrom_data.keys()))
        chrom_lengths = np.array(list(chrom_data.values()))

        # Calculate weights for chromosome sampling
        chrom_weights = chrom_lengths / np.sum(chrom_lengths)

        # Generate all random choices at once
        chrom_indices = np.random.choice(len(chromosomes), size=2 * num_intervals, p=chrom_weights)
        selected_chroms = chromosomes[chrom_indices]
        selected_lengths = chrom_lengths[chrom_indices]

        # Generate random strands and tissues for all intervals
        strands = np.random.choice(["+", "-"], size=2 * num_intervals)
        tissues = np.random.choice(self.tissues, size=2 * num_intervals)

        # Calculate start positions for all intervals
        max_starts = np.maximum(selected_lengths - self.embedding_window, 0)
        starts = np.random.randint(0, max_starts + 1, size=2 * num_intervals)
        ends = starts + np.minimum(self.embedding_window, selected_lengths)

        # Filter out intervals that overlap with blacklist
        if self.blacklist is not None:
            intervals = self._filter_blacklist_intervals(
                selected_chroms, starts, ends, strands, tissues
            )[:num_intervals]
        else:
            intervals = np.column_stack(
                (selected_chroms, starts, ends, strands, tissues)
            )[:num_intervals]

        if intervals.shape[0] < num_intervals:
            raise ValueError(
                f"Only {intervals.shape[0]} intervals generated, expected {num_intervals}"
            )

        # Generate random interval types
        interval_types = np.random.randint(1, 5, size=num_intervals)

        # Generate sub-intervals
        left_intervals = np.zeros(
            (num_intervals, 5), dtype=object
        )  # [chrom, begin, end, strand, tissue]
        right_intervals = np.zeros(
            (num_intervals, 5), dtype=object
        )

        type_1_idx = np.where(interval_types == 1)[0]
        if len(type_1_idx) > 0:
            left_intervals[type_1_idx], right_intervals[type_1_idx] = (
                self._generate_overlapping_intervals(intervals[type_1_idx])
            )

        type_2_idx = np.where(interval_types == 2)[0]
        if len(type_2_idx) > 0:
            left_intervals[type_2_idx], right_intervals[type_2_idx] = (
                self._generate_adjacent_intervals(intervals[type_2_idx])
            )

        type_3_idx = np.where(interval_types == 3)[0]
        if len(type_3_idx) > 0:
            left_intervals[type_3_idx], right_intervals[type_3_idx] = (
                self._generate_nested_intervals(intervals[type_3_idx])
            )

        # For type 4 we just need to change strain of previous interval
        type_4_idx = np.where(interval_types == 4)[0]
        if len(type_4_idx) > 0:
            left_intervals[type_4_idx] = intervals[type_4_idx]
            right_intervals[type_4_idx] = intervals[type_4_idx]
            # Flip the strand to make it antiparallel
            right_intervals[type_4_idx, 3] = np.where(right_intervals[type_4_idx, 3] == "-", "+", "-")


        # Check that all intervals are non-zero
        if np.any(left_intervals == 0) or np.any(right_intervals == 0):
            # Print the intervals that are still zero
            print("Found zero intervals")
            zero_intervals = np.where(left_intervals == 0)
            print("intervals")
            print(intervals[zero_intervals, :])
            print("left_intervals")
            print(left_intervals[zero_intervals, :])
            print("right_intervals")
            print(right_intervals[zero_intervals, :])
            print("interval_types")
            print(interval_types[zero_intervals])
            print("interval_types.shape")
            print(interval_types.shape)
            raise ValueError("Some intervals are still zero")

        return (
            left_intervals, intervals, 
            right_intervals, intervals, 
            interval_types
        )

    def _generate_overlapping_intervals(self, intervals):
        """Generates overlapping intervals with random overlap length and position. Returns left and right sub-intervals as numpy arrays."""

        # Extract components from intervals array
        chroms = intervals[:, 0]
        begins = intervals[:, 1].astype(int)
        ends = intervals[:, 2].astype(int)
        strands = intervals[:, 3]
        tissues = intervals[:, 4]

        # Calculate total lengths for all intervals
        total_lengths = ends - begins

        # Generate overlap lengths: uniform from 75% to 100% of total length
        min_overlaps = 3 * total_lengths // 4
        overlap_lengths = np.random.randint(min_overlaps, total_lengths + 1)

        # Generate left interval biases: how far from start the left intervals begin
        max_biases = total_lengths - overlap_lengths
        left_biases = np.random.randint(0, max_biases + 1)

        # Generate left interval lengths: uniform from 25% of total to overlap length
        min_left_lengths = total_lengths // 4
        left_lengths = np.random.randint(min_left_lengths, overlap_lengths + 1)

        # Generate right interval lengths: ensure minimum 25% and maximum overlap
        right_min_lengths = np.maximum(total_lengths // 4, overlap_lengths - left_lengths + 1)
        right_lengths = np.random.randint(right_min_lengths, overlap_lengths + 1)

        # Construct left sub-intervals
        left_starts = begins + left_biases
        left_ends = left_starts + left_lengths
        left_sub_intervals = np.column_stack((chroms, left_starts, left_ends, strands, tissues))

        # Construct right sub-intervals (overlapping with left)
        right_ends = begins + overlap_lengths
        right_starts = right_ends - right_lengths
        right_sub_intervals = np.column_stack((chroms, right_starts, right_ends, strands, tissues))

        return left_sub_intervals, right_sub_intervals

    def _generate_adjacent_intervals(self, intervals):
        """Generate adjacent intervals that touch but don't overlap."""
        # Extract components from intervals array
        chroms = intervals[:, 0]
        begins = intervals[:, 1].astype(int)
        ends = intervals[:, 2].astype(int)
        strands = intervals[:, 3]
        tissues = intervals[:, 4]

        # Calculate total lengths for all intervals
        total_lengths = ends - begins

        # Determine interval lengths: 50% to 100% of total length
        min_lengths = total_lengths // 2
        interval_lengths = np.random.randint(min_lengths, total_lengths + 1)

        # Determine interval left biases: random from 0 to total length - interval length
        max_biases = total_lengths - interval_lengths
        left_biases = np.random.randint(0, max_biases + 1)

        # Determine interval split points
        split_points = np.random.randint(total_lengths // 8, interval_lengths - total_lengths // 8)

        # Construct left intervals
        left_starts = begins + left_biases
        left_ends = left_starts + split_points
        left_intervals = np.column_stack((chroms, left_starts, left_ends, strands, tissues))

        # Construct right intervals
        right_starts = left_ends  # They touch at this point
        right_ends = right_starts + (interval_lengths - split_points)
        right_intervals = np.column_stack((chroms, right_starts, right_ends, strands, tissues))

        return left_intervals, right_intervals

    def _generate_nested_intervals(self, intervals):
        """Generate nested intervals where one interval is fully contained within another."""
        # Extract components from intervals array
        chroms = intervals[:, 0]
        begins = intervals[:, 1].astype(int)
        ends = intervals[:, 2].astype(int)
        strands = intervals[:, 3]
        tissues = intervals[:, 4]

        # Calculate total lengths for all intervals
        total_lengths = ends - begins

        # Determine outer interval lengths: 50% to 100% of total length
        min_outer_lengths = total_lengths // 2
        outer_lengths = np.random.randint(min_outer_lengths, total_lengths + 1)

        # Calculate inner interval lengths: 10% to 75% of outer length
        min_inner_lengths = total_lengths // 8
        max_inner_lengths = 3 * outer_lengths // 4
        inner_lengths = np.random.randint(min_inner_lengths, max_inner_lengths + 1)

        # Determine outer interval positions: random from 0 to total length - outer length
        max_outer_starts = total_lengths - outer_lengths
        outer_starts = np.random.randint(0, max_outer_starts + 1)

        # Calculate inner interval positions: random from 0 to outer length - inner length
        max_inner_starts = outer_lengths - inner_lengths
        inner_starts = np.random.randint(0, max_inner_starts + 1)

        # Construct outer intervals
        outer_interval_starts = begins + outer_starts
        outer_interval_ends = outer_interval_starts + outer_lengths
        outer_intervals = np.column_stack(
            (chroms, outer_interval_starts, outer_interval_ends, strands, tissues)
        )

        # Construct inner intervals
        inner_interval_starts = outer_interval_starts + inner_starts
        inner_interval_ends = inner_interval_starts + inner_lengths
        inner_intervals = np.column_stack(
            (chroms, inner_interval_starts, inner_interval_ends, strands, tissues)
        )

        return outer_intervals, inner_intervals


    def _process_predefined_dataset(self, df: pd.DataFrame):
        """
        Process a predefined dataset into the required format.
        """


        if "strand" not in df.columns:
            df["strand"] = "+"
        if "tissue" not in df.columns:
            df["tissue"] = self.tissues[0] if self.tissues else "ALL"

        intervals = df[["chrom", "start", "end", "strand", "tissue"]].to_numpy()
        padded_intervals = self._pad_interval(intervals, self.embedding_window)
        interval_types = np.zeros(len(intervals), dtype=int)
        
        return (intervals, padded_intervals, intervals, padded_intervals, interval_types)

    def _split_omics_data(self, all_data, train_size, val_size, test_size):
        """
        Split the generated omics data into train/val/test splits.
        
        Parameters:
        - all_data: Tuple of (left_intervals, pad_left_intervals, right_intervals, pad_right_intervals, interval_types)
        - train_size: Number of training samples
        - val_size: Number of validation samples
        - test_size: Number of test samples
        
        Returns:
        - train_data, val_data, test_data: Tuples of split data
        """
        left_intervals, pad_left_intervals, right_intervals, pad_right_intervals, interval_types = all_data
        total_size = len(left_intervals)
        
        # Calculate split indices
        train_end = train_size
        val_end = train_end + val_size
        test_end = val_end + test_size
        
        # Ensure we don't exceed the total size
        if test_end > total_size:
            raise ValueError(f"Requested total size {train_size + val_size + test_size} exceeds generated data size {total_size}")
        
        # Split the data
        train_data = (
            left_intervals[:train_end],
            pad_left_intervals[:train_end],
            right_intervals[:train_end],
            pad_right_intervals[:train_end],
            interval_types[:train_end]
        )
        
        val_data = (
            left_intervals[train_end:val_end],
            pad_left_intervals[train_end:val_end],
            right_intervals[train_end:val_end],
            pad_right_intervals[train_end:val_end],
            interval_types[train_end:val_end]
        )
        
        test_data = (
            left_intervals[val_end:test_end],
            pad_left_intervals[val_end:test_end],
            right_intervals[val_end:test_end],
            pad_right_intervals[val_end:test_end],
            interval_types[val_end:test_end]
        )
        
        return train_data, val_data, test_data

    def prepare_data(self):
        """
        Prepare target features and generate intervals.
        This method is called only on the main process in multi-node scenarios.
        """
        self.target_features = load(f"data/{self.org}/SupportFiles/target_features.pkl")

        # Process predefined datasets
        if self.train_df is not None:
            self.train_data = self._process_predefined_dataset(self.train_df)
        if self.val_df is not None:
            self.val_data = self._process_predefined_dataset(self.val_df)
        if self.test_df is not None:
            self.test_data = self._process_predefined_dataset(self.test_df)

        # Determine which datasets need to be generated
        generate_train = self.train_df is None
        generate_val = self.val_df is None
        generate_test = self.test_df is None

        # Store the intervals as class attributes for reproducibility across workers
        if self.enable_omics_sampling:
            # Calculate total size for missing datasets
            total_size = 0
            if generate_train:
                total_size += self.train_size
            if generate_val:
                total_size += self.val_size
            if generate_test:
                total_size += self.test_size

            if total_size > 0:
                all_omics_data = self._generate_omics_driven_intervals(
                    total_size, seed=self.test_seed, exclude_chrM=self.exclude_chrM
                )

                # Split the generated data
                current_pos = 0
                if generate_train:
                    train_end = current_pos + self.train_size
                    self.train_data = tuple(d[current_pos:train_end] for d in all_omics_data)
                    current_pos = train_end
                if generate_val:
                    val_end = current_pos + self.val_size
                    self.val_data = tuple(d[current_pos:val_end] for d in all_omics_data)
                    current_pos = val_end
                if generate_test:
                    test_end = current_pos + self.test_size
                    self.test_data = tuple(d[current_pos:test_end] for d in all_omics_data)
        else:
            if generate_train:
                self.train_data = self._generate_random_intervals(
                    self.train_size, seed=self.test_seed, exclude_chrM=self.exclude_chrM
                )
            if generate_test:
                self.test_data = self._generate_random_intervals(
                    self.test_size, seed=self.test_seed, exclude_chrM=self.exclude_chrM
                )
            if generate_val:
                self.val_data = self._generate_random_intervals(
                    self.val_size, seed=self.test_seed + 1, exclude_chrM=self.exclude_chrM
                )

    def setup(self, stage: str):
        """
        Setup datasets for different stages.
        This method is called on every process in multi-node scenarios.
        """
        if stage == "fit":
            self.train_dataset = RandomEmbeddingDataset(
                self.org,
                self.target_features,
                self.train_data[0], self.train_data[1],
                self.train_data[2], self.train_data[3],
                self.train_data[4],
                self.token_len,
                self.table_seq_len
            )           

            self.val_dataset = RandomEmbeddingDataset(
                self.org,
                self.target_features,
                self.val_data[0], self.val_data[1],
                self.val_data[2], self.val_data[3],
                self.val_data[4],
                self.token_len,
                self.table_seq_len
            )

        if stage == "test":
            self.test_dataset = RandomEmbeddingDataset(
                self.org,
                self.target_features,
                self.test_data[0], self.test_data[1],
                self.test_data[2], self.test_data[3],
                self.test_data[4],
                self.token_len,
                self.table_seq_len,
            )

        if stage == "predict":
            # For prediction, use the same as test intervals
            self.predict_dataset = RandomEmbeddingDataset(
                self.org,
                self.target_features,
                self.test_data[0], self.test_data[1],
                self.test_data[2], self.test_data[3],
                self.test_data[4],
                self.token_len,
                self.table_seq_len,
            )

    def train_dataloader(self):
        return data.DataLoader(
            self.train_dataset,
            shuffle=False,
            batch_size=int(self.batch_size),
            num_workers=int(self.loader_njobs),
            collate_fn=self.collate_fn,
            sampler=ContrastiveSampler(self.train_dataset),
        )

    def val_dataloader(self):
        return data.DataLoader(
            self.val_dataset,
            shuffle=False,
            batch_size=int(self.batch_size),
            num_workers=int(self.loader_njobs),
            collate_fn=self.collate_fn,
            sampler=ContrastiveSampler(self.val_dataset),
        )

    def test_dataloader(self):
        return data.DataLoader(
            self.test_dataset,
            shuffle=False,
            batch_size=int(self.batch_size) * 8,
            num_workers=int(self.loader_njobs),
            collate_fn=self.collate_fn,
            sampler=ContrastiveSampler(self.test_dataset),
        )

    def predict_dataloader(self):
        return data.DataLoader(
            self.predict_dataset,
            shuffle=False,
            batch_size=int(self.batch_size) * 8,
            num_workers=int(self.loader_njobs),
            collate_fn=self.collate_fn,
            sampler=ContrastiveSampler(self.predict_dataset),
        )
