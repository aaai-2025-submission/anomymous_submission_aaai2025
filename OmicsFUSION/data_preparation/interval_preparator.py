# Standard library imports
import logging
import os
import random
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

# Third-party imports
import numpy as np
import pandas as pd
import pyranges as pr
from Bio import SeqIO
from joblib import Parallel, delayed, dump, load
from sklearn.model_selection import train_test_split
from tqdm import tqdm, trange

# Local imports
from ..config import GENOME_CONFIGS, HYPERPARAMETERS, get_data_path, get_project_root

logger = logging.getLogger(__name__)


def get_omics_vector(target_df: pd.DataFrame, chr: str, begin: int, end: int) -> np.ndarray:
    """
    Creates a binary vector representation of genomic features within a specified range.

    Args:
        target_pr (pr.pyranges_main.PyRanges): PyRanges object containing genomic features
        chr (str): Chromosome name
        begin (int): Start position of the range
        end (int): End position of the range

    Returns:
        np.ndarray: Binary vector where 1 indicates presence of a feature at that position
    """
    # Creating ndarray from bed files within selected range with no python loops
    # Initialize a result vector with zeros, length is the range from begin to end
    res_vec = np.zeros(end - begin, dtype=int)

    # Filter the DataFrame to get only the rows where the 'Chromosome' column matches the given chromosome
    target_chrm = target_df[target_df["Chromosome"] == chr]

    # Find the left index where the 'Start' column value is just greater than or equal to 'begin'
    ind_left = np.searchsorted(target_chrm["Start"], begin, "right") - 1

    # Find the right index where the 'End' column value is just less than or equal to 'end'
    ind_right = np.searchsorted(target_chrm["End"], end, "left") + 1

    # Extract the 'Start', 'End', and 'Values' columns for the selected indices
    start_positions = target_chrm.iloc[ind_left:ind_right]["Start"].values
    end_positions = target_chrm.iloc[ind_left:ind_right]["End"].values
    values = np.repeat([1], len(start_positions))

    # Calculate the lengths of the intervals
    lengths = end_positions - start_positions

    # Calculate the cumulative sum of the lengths
    lengths_cumsum = np.concatenate(([0], np.cumsum(lengths)))

    # Repeat the values according to the lengths
    repeated_values = np.repeat(values, lengths)

    # Calculate the indices in the result vector
    indices = np.repeat(start_positions - begin, lengths) + (
        np.arange(lengths_cumsum[-1]) - np.repeat(lengths_cumsum[:-1], lengths)
    )

    # Filter the indices to be within the valid range
    valid_indices = (indices >= 0) & (indices < (end - begin))

    # Fill the result vector with the repeated values at the valid indices
    res_vec[indices[valid_indices]] = repeated_values[valid_indices]

    return res_vec


def divide_chromosomes_total_N(dna_lens, N=10, W=2**16):
    """
    Divides chromosomes into N approximately equal-sized regions.
    Handles both long and very short DNA sequences.

    Args:
        dna_lens (dict): Dictionary mapping chromosome names to their lengths
        N (int): Number of regions to divide the genome into
        W (int): Window size for alignment

    Returns:
        list: List of [chromosome, begin, end] triplets representing the regions
    """
    # Total length of all chromosomes
    total_length = sum(dna_lens.values())

    # Calculate the approximate size of each sub-region across all chromosomes
    # For very short sequences, ensure we don't try to create regions smaller than W
    if total_length < N * W:
        # If total length is too small, just create one region per chromosome
        subregion_size = W
    else:
        subregion_size = total_length // N
        # Round to nearest multiple of W, but ensure it's at least W
        subregion_size = max(W, round(subregion_size / W) * W)

    # Initialize an empty list to hold the [chrm, begin, end] triplets
    chromosome_regions = []

    for chrm, length in tqdm(dna_lens.items()):
        current_position = 0
        while current_position < length:
            # For very short chromosomes, just take the whole chromosome
            if length < W:
                chromosome_regions.append([chrm, 0, length])
                break

            # Calculate the end position for the current sub-region
            remaining_in_chromosome = length - current_position
            if remaining_in_chromosome >= subregion_size:
                end_position = current_position + subregion_size
            else:
                # If remaining length is less than W, include it in the previous region
                if remaining_in_chromosome < W and chromosome_regions:
                    # Extend the last region to include the remaining sequence
                    chromosome_regions[-1][2] = length
                    break
                else:
                    end_position = length  # Take whatever is left

            chromosome_regions.append([chrm, current_position, end_position])
            current_position = end_position

    return chromosome_regions


def process_intervals(chrm, DNA_len, target_tissues, begin, end, W_gen):
    """
    Processes genomic intervals for a given chromosome and range.

    Args:
        chrm (str): Chromosome name
        DNA_len (int): Length of the chromosome
        target_tissues (list): List of target tissues
        begin (int): Start position
        end (int): End position
        W_gen (int): Window size for generation

    Returns:
        list: List of processed intervals [chromosome, start, end, strand, tissue]
    """
    loc_int = []
    for st in trange(begin, end, W_gen):
        interval = [max(min(st, DNA_len - W_gen), 0), min(st + W_gen, DNA_len)]
        for st in ["+", "-"]:
            for ts in target_tissues:
                loc_int.append([chrm, interval[0], interval[1], st, ts])
    return loc_int


def process_full_intervals(chrm, DNA_loc, bl_list, target_tissues, begin, end, W):
    """
    Processes full genomic intervals considering blacklist regions and N content.

    Args:
        chrm (str): Chromosome name
        DNA_loc (str): DNA sequence for the chromosome
        bl_list (pr.PyRanges): Blacklist regions
        target_tissues (list): List of target tissues
        begin (int): Start position
        end (int): End position
        W (int): Window size

    Returns:
        list: List of valid intervals [chromosome, start, end, strand, tissue]
    """
    bl_count_v = get_omics_vector(bl_list, chrm, begin, end)
    loc_int = []
    for st in range(begin, end, W):
        interval = [max(min(st, len(DNA_loc) - W), 0), min(st + W, len(DNA_loc))]
        N_count = sum([bp == "N" for bp in DNA_loc[interval[0] : interval[1]]])
        bl_count = bl_count_v[interval[0] - begin : interval[1] - begin].sum()
        if N_count > W / 2 or bl_count > 0:
            continue
        else:
            for st in ["+", "-"]:
                for ts in target_tissues:
                    loc_int.append([chrm, interval[0], interval[1], st, ts])
    return loc_int


def process_omics_files(file: str, org: str) -> tuple:
    """
    Processes omics files and returns tissue and feature information.

    Args:
        file (str): Path to the omics file (relative to omics_dir)
        org (str): Organism name

    Returns:
        tuple: (tissue, feature_name)
    """
    # Parse path: "Oth/{tissue}/05.{feature}.AllCell.bed"
    parts = file.split("/")
    group = parts[0]  # "Oth"
    tissue = parts[1]  # tissue name
    file_name = parts[2]  # "05.{feature}.AllCell.bed"

    # Parse filename: "05.{feature}.AllCell.bed"
    name_parts = file_name.split(".")
    feature = name_parts[1]  # feature name

    return (tissue, feature)


def generate_test_dna_sequence(length: int) -> str:
    pattern = "ACTG"
    num_patterns = length // len(pattern) + 1
    return (pattern * num_patterns)[:length]


def load_dna_sequence(org: str) -> dict:
    """
    Load DNA sequence from pickle file or FASTA file.
    For test genome, generates a reproducible sequence.

    Args:
        org (str): Organism name

    Returns:
        dict: Dictionary mapping chromosome names to their sequences
    """
    logger.info("Loading DNA sequence")

    if org == "test_genome":
        logger.info("Generating test genome sequence")
        # Generate sequences for test genome
        DNA_seq = {
            "chr1": generate_test_dna_sequence(GENOME_CONFIGS["test_genome"]["dna_lens"]["chr1"])
        }
        # Save the generated sequence
        dna_seq_path = get_data_path(org, "SupportFiles", f"{org}_DNA_seq.pkl")
        dump(DNA_seq, dna_seq_path, 3)
        return DNA_seq

    # For real genomes, load from file
    dna_seq_path = get_data_path(org, "SupportFiles", f"{org}_DNA_seq.pkl")
    if not dna_seq_path.exists():
        logger.info("DNA sequence pickle file not found. Loading from FASTA file...")
        fasta_file = get_data_path(org, "DNA", f"{org}.fa")
        if not fasta_file.exists():
            logger.error(f"FASTA file not found at {fasta_file}")
            sys.exit(1)
        DNA_seq = SeqIO.index(str(fasta_file), "fasta")
        DNA_seq = {chrm: str(DNA_seq[chrm].seq) for chrm in DNA_seq}
        logger.info("Saving DNA sequence to pickle file...")
        dump(DNA_seq, dna_seq_path, 3)
    else:
        DNA_seq = load(dna_seq_path)
    return DNA_seq


def load_blacklist(org: str) -> pd.DataFrame:
    """
    Load blacklist regions if they exist.

    Args:
        org (str): Organism name

    Returns:
        pd.DataFrame: DataFrame containing blacklist regions
    """
    blacklist_path = get_data_path(org, "DNA", f"{org}-blacklist.v2.bed")
    if blacklist_path.exists():
        logger.info("Loading blacklist regions")
        bl_list = pr.read_bed(str(blacklist_path)).df
    else:
        logger.info("No blacklist regions found")
        bl_list = pd.DataFrame([["chr1", 0, 10]], columns=["Chromosome", "Start", "End"])
    return bl_list


def get_target_tissues_and_features(org: str) -> tuple:
    """
    Get target tissues and features based on available data.

    Args:
        org (str): Organism name

    Returns:
        tuple: (target_tissues, target_features)
    """
    if org != "test_genome":
        logger.info("Processing target tissues and features")
        omics_dir = get_data_path(org, "OMICS")
        cou = Counter([i.split(".")[1] for i in os.listdir(omics_dir)])
        target_tissues = sorted(
            [
                key
                for key, it in cou.items()
                if it >= HYPERPARAMETERS["feature_thresholds"]["min_tissue_count"]
            ]
        )
        cou = Counter(
            [i.split(".")[3] for i in os.listdir(omics_dir) if i.split(".")[1] in target_tissues]
        )
        target_features = sorted(
            {
                key
                for key, it in cou.items()
                if it >= HYPERPARAMETERS["feature_thresholds"]["min_feature_count"]
            }
            - HYPERPARAMETERS["feature_filtering"]["excluded_features"]
        )
    else:
        target_tissues = ["ALL"]
        target_features = ["Feu1", "Feu2", "Feu3", "Feu4", "Feu5"]
    return target_tissues, target_features


def process_all_intervals(org: str, target_tissues: list, W: int) -> None:
    """
    Process all intervals for the genome.

    Args:
        org (str): Organism name
        target_tissues (list): List of target tissues
        W (int): Window size
    """
    logger.info("Processing all intervals")
    regions_total_N = divide_chromosomes_total_N(
        GENOME_CONFIGS[org]["dna_lens"],
        N=HYPERPARAMETERS["interval_processing"]["all_intervals"]["N"],
        W=W,
    )

    res = Parallel(
        n_jobs=HYPERPARAMETERS["parallel_processing"][
            "standard" if org != "test_genome" else "test"
        ]
    )(
        delayed(process_intervals)(
            chrom, GENOME_CONFIGS[org]["dna_lens"][chrom], target_tissues, begin, end, W
        )
        for (chrom, begin, end) in regions_total_N
    )

    all_intervals = [interval for loc_int in res for interval in loc_int]

    pd.DataFrame(all_intervals).to_pickle(get_data_path(org, "SupportFiles", "all_intervals.pkl"))

    return all_intervals


def process_full_intervals_for_window(
    org: str, DNA_seq: dict, bl_list: pd.DataFrame, target_tissues: list, W_gen: int
) -> None:
    """
    Process full intervals for a specific window size.

    Args:
        org (str): Organism name
        DNA_seq (dict): Dictionary of DNA sequences
        bl_list (pd.DataFrame): Blacklist regions
        target_tissues (list): List of target tissues
        W_gen (int): Window size for generation
    """
    logger.info(f"Processing full intervals for window size {W_gen}")
    regions_total_N = divide_chromosomes_total_N(
        GENOME_CONFIGS[org]["dna_lens"],
        N=HYPERPARAMETERS["interval_processing"]["full_intervals"]["N"],
        W=W_gen,
    )

    res = Parallel(
        n_jobs=HYPERPARAMETERS["parallel_processing"][
            "standard" if org != "test_genome" else "test"
        ]
    )(
        delayed(process_full_intervals)(
            chrom,
            deepcopy(DNA_seq[chrom]),
            deepcopy(bl_list),
            deepcopy(target_tissues),
            begin,
            end,
            W_gen,
        )
        for (chrom, begin, end) in tqdm(regions_total_N)
    )

    full_intervals = [interval for loc_int in res for interval in loc_int]
    logger.info("Dividing intervals into train and test sets")
    regions = list(set([tuple(i[:3]) for i in full_intervals]))
    regions_train, regions_test = train_test_split(
        regions,
        test_size=HYPERPARAMETERS["train_test_split"]["test_size"],
        random_state=HYPERPARAMETERS["train_test_split"]["random_seed"],
    )
    regions_train, regions_test = set(regions_train), set(regions_test)

    random.seed(HYPERPARAMETERS["train_test_split"]["random_seed"])
    train_intervals = [i for i in full_intervals if tuple(i[:3]) in regions_train]
    test_intervals = [i for i in full_intervals if tuple(i[:3]) in regions_test]
    random.shuffle(train_intervals)
    random.shuffle(test_intervals)

    train_intervals_subset = random.sample(train_intervals, len(train_intervals) // 100)
    test_intervals_subset = random.sample(test_intervals, len(test_intervals) // 100)
    logger.info("Saving processed intervals")
    pd.DataFrame(full_intervals).to_pickle(
        get_data_path(org, "SupportFiles", f"full_intervals_{str(W_gen)}.pkl")
    )
    pd.DataFrame(train_intervals).to_pickle(
        get_data_path(org, "SupportFiles", f"train_intervals_{str(W_gen)}.pkl")
    )
    pd.DataFrame(test_intervals).to_pickle(
        get_data_path(org, "SupportFiles", f"test_intervals_{str(W_gen)}.pkl")
    )


def generate_test_intervals(start: int, length: int, pattern_type: str) -> list:
    """
    Generate a list of intervals based on different pattern types.
    All patterns are completely deterministic.

    Args:
        start (int): Starting position
        length (int): Total length to cover
        pattern_type (str): Type of pattern to generate

    Returns:
        list: List of (start, end) tuples
    """
    intervals = []
    current_pos = start

    if pattern_type == "dense":
        # Dense pattern: fixed small intervals with fixed small gaps
        interval_length = 100
        gap_length = 30
        while current_pos < start + length:
            intervals.append((current_pos, current_pos + interval_length))
            current_pos += interval_length + gap_length

    elif pattern_type == "sparse":
        # Sparse pattern: fixed larger intervals with fixed bigger gaps
        interval_length = 300
        gap_length = 1500
        while current_pos < start + length:
            intervals.append((current_pos, current_pos + interval_length))
            current_pos += interval_length + gap_length

    elif pattern_type == "clustered":
        # Clustered pattern: fixed number of intervals per cluster with fixed gaps
        cluster_size = 4
        interval_length = 150
        small_gap = 20
        large_gap = 6000
        while current_pos < start + length:
            # Generate a cluster
            for i in range(cluster_size):
                intervals.append((current_pos, current_pos + interval_length))
                current_pos += interval_length + small_gap
            # Large gap after cluster
            current_pos += large_gap

    elif pattern_type == "periodic":
        # Periodic pattern: regular intervals with consistent spacing
        period = 5000
        interval_length = 200
        while current_pos < start + length:
            intervals.append((current_pos, current_pos + interval_length))
            current_pos += period

    elif pattern_type == "exponential":
        # Exponential pattern: intervals with exponentially increasing gaps
        base_gap = 100
        interval_length = 150
        for i in range(20):  # Fixed number of intervals
            intervals.append((current_pos, current_pos + interval_length))
            gap = base_gap * (2 ** (i % 4))  # Cycle through 4 different gap sizes
            current_pos += interval_length + int(gap)

    return intervals


def generate_test_omics_files(org: str) -> None:
    """
    Generate reproducible test omics files for the test genome.

    Args:
        org (str): Organism name (should be 'test_genome')
    """
    if org != "test_genome":
        return

    logger.info("Generating test omics files")
    omics_dir = get_data_path(org, "OMICS")
    omics_dir.mkdir(parents=True, exist_ok=True)

    # Define different pattern types for features
    patterns = {
        "Feu1": ("dense", 0),  # Dense pattern starting at 0
        "Feu2": ("sparse", 10000),  # Sparse pattern starting at 10000
        "Feu3": ("clustered", 0),  # Clustered pattern starting at 0
        "Feu4": ("periodic", 0),  # Periodic pattern starting at 0
        "Feu5": ("exponential", 0),  # Exponential pattern starting at 0
    }

    # Generate files for each tissue and feature combination
    for tissue in ["ALL"]:
        for feature, (pattern_type, start_pos) in patterns.items():
            # Generate intervals
            intervals = generate_test_intervals(
                start_pos, GENOME_CONFIGS["test_genome"]["dna_lens"]["chr1"], pattern_type
            )

            # Create bed file content with deterministic scores
            bed_content = []
            for i, (start, end) in enumerate(intervals):
                # Generate a deterministic score based on position and feature
                # Score will be between 100 and 400, varying by feature and position
                base_score = 100 + (len(feature) * 50)  # Base score depends on feature name
                position_factor = (i % 5) * 50  # Score varies in cycles of 5
                score = base_score + position_factor
                bed_content.append(f"chr1\t{start}\t{end}\t{score}\n")

            # Write to file
            os.makedirs(omics_dir / f"Oth/{tissue}", exist_ok=True)
            file_path = omics_dir / f"Oth/{tissue}/05.{feature}.AllCell.bed"
            with open(file_path, "w") as f:
                f.writelines(bed_content)

    logger.info(f"Generated {len(patterns)} test omics files with different patterns")


def process_omics_data(org: str, target_tissues: list, target_features: list) -> None:
    """
    Process omics files and save availability data.

    Args:
        org (str): Organism name
        target_tissues (list): List of target tissues
        target_features (list): List of target features
    """
    logger.info("Processing omics files")

    # Generate test files if needed
    if org == "test_genome":
        generate_test_omics_files(org)

    # Here we read the omics files and save the availability data
    omics_dir = get_data_path(org, "OMICS")

    # Collect all omics files from subdirectories
    omics_files = []
    for root, dirs, files in os.walk(omics_dir):
        for file in files:
            if file.endswith(".bed"):
                # Get relative path from omics_dir
                rel_path = os.path.relpath(os.path.join(root, file), omics_dir)
                omics_files.append(rel_path)

    res = Parallel(n_jobs=HYPERPARAMETERS["omics_processing"]["n_jobs"])(
        delayed(process_omics_files)(file, org)
        for file in tqdm(omics_files)
        if len(file.split("/")) >= 3  # Ensure it has the expected structure
        and file.split("/")[1] in target_tissues
        and file.split("/")[2].split(".")[1] in target_features
    )

    available_omics = defaultdict(set)
    for tissue, feature in res:
        available_omics[tissue].add(feature)

    logger.info("Saving availability data")
    for tissue in target_tissues:
        avl_dir = get_data_path(org, "Subtables", "avl")
        avl_dir.mkdir(parents=True, exist_ok=True)
        dump(list(available_omics[tissue]), avl_dir / f"{tissue}.pkl")


def process_dna_subsequences(org: str, DNA_seq: dict, intervals: list) -> None:
    """
    Generate DNA subsequences for each interval and save them to files.

    Args:
        org (str): Organism name
        target_tissues (list): List of target tissues
        W (int): Window size
    """
    logger.info("Generating DNA subsequences for intervals")

    # Create output directory
    output_dir = get_data_path(org, "Subtables", "dna")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Process each interval
    for interval in tqdm(intervals):
        chrom = interval[0]
        begin = int(interval[1])
        end = int(interval[2])

        # Extract DNA sequence
        dna_seq = DNA_seq[chrom][begin:end].upper()

        # Create directory if it doesn't exist
        output_dir_chrom = output_dir / chrom
        output_dir_chrom.mkdir(parents=True, exist_ok=True)

        # Save to file
        output_file = output_dir_chrom / f"{begin}_{end}.txt"
        with open(output_file, "w") as f:
            f.write(dna_seq)

    logger.info("Finished generating DNA subsequences")


def generate_and_execute_commands(org: str, target_tissues: list) -> None:
    """
    Generate and execute omics data generation tasks using joblib Parallel.

    Args:
        org (str): Organism name
        target_tissues (list): List of target tissues
    """
    logger.info("Generating omics data generation tasks")

    # Import the omics_generator module
    import importlib.util

    omics_generator_path = get_project_root() / "src" / "data_preparation" / "omics_generator.py"
    spec = importlib.util.spec_from_file_location("omics_generator", omics_generator_path)
    omics_generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(omics_generator)

    # Create task parameters
    tasks = []
    if org != "test_genome":
        tasks.extend(
            [
                (chroms, tissue, org)
                for chroms in GENOME_CONFIGS[org]["chroms"]
                for tissue in target_tissues
            ]
        )

    tasks.extend([(chroms, "ALL", org) for chroms in GENOME_CONFIGS[org]["chroms"]])

    random.shuffle(tasks)
    logger.info("Executing omics data generation tasks")

    # Execute tasks in parallel
    Parallel(
        n_jobs=HYPERPARAMETERS["parallel_processing"][
            "standard" if org != "test_genome" else "test"
        ]
    )(delayed(omics_generator.main)(chroms, tissue, org) for chroms, tissue, org in tqdm(tasks))


def process_genome(org: str):
    """
    Process genomic intervals and prepare data for analysis.

    Args:
        org (str): Organism name (hg38, mm10, or test_genome)
    """
    if org not in GENOME_CONFIGS:
        logger.error(f"Unsupported genome: {org}")
        sys.exit(1)

    logger.info(f"Processing genome: {org}")

    # Create SupportFiles directory if it doesn't exist
    support_files_dir = get_data_path(org, "SupportFiles")
    support_files_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Ensuring SupportFiles directory exists at {support_files_dir}")

    # Set window sizes
    window_config = HYPERPARAMETERS["window_sizes"]["standard" if org != "test_genome" else "test"]
    W = window_config["W"]
    W_gens = window_config["W_gens"]

    # Load data
    DNA_seq = load_dna_sequence(org)
    bl_list = load_blacklist(org)
    target_tissues, target_features = get_target_tissues_and_features(org)

    # Save target tissues and features
    logger.info("Saving target tissues and features")
    dump(target_tissues, support_files_dir / "target_tissues.pkl")
    dump(target_features, support_files_dir / "target_features.pkl")

    # Process intervals
    intervals = process_all_intervals(org, target_tissues, W)

    # Generate DNA subsequences for each interval
    process_dna_subsequences(org, DNA_seq, intervals)

    # Process full intervals for different window sizes
    for W_gen in W_gens:
        process_full_intervals_for_window(org, DNA_seq, bl_list, target_tissues, W_gen)

    # Process omics data
    process_omics_data(org, target_tissues, target_features)

    # Generate and execute commands
    generate_and_execute_commands(org, target_tissues)

    logger.info("Processing completed successfully")


def main():
    """
    Main function to handle command line arguments and initiate genome processing.
    """
    if len(sys.argv) < 2:
        logger.error("Please specify genome (hg38, mm10, or test_genome)")
        sys.exit(1)

    org = sys.argv[1]
    process_genome(org)


if __name__ == "__main__":
    main()
