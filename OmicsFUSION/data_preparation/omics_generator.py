import os
import sys
import warnings

import numpy as np
import pandas as pd
import pyranges as pr
from joblib import load
from tqdm import tqdm


def get_project_root():
    """Get the absolute path to the project root directory."""
    current_path = os.path.abspath(os.path.dirname(__file__))
    if current_path.endswith("src/data_preparation"):
        return os.path.dirname(os.path.dirname(current_path))
    return current_path


def get_data_path(org):
    """Get the absolute path to the data directory."""
    return os.path.join(get_project_root(), "data", org)


def get_subset_table(
    target_df: pd.DataFrame, feature: str, chr: str, begin: int, end: int
) -> pd.DataFrame:
    """
    Find intervals in target_df that intersect with the given interval [chr, begin, end].

    Args:
        target_df: DataFrame with 'Chromosome', 'Start', and 'End' columns
        feature: Name of the feature to add to the result
        chr: Chromosome to filter on
        begin: Start position of the interval
        end: End position of the interval

    Returns:
        DataFrame containing intersecting intervals with added feature_name column
    """
    # First filter by chromosome
    target_df = target_df[target_df["Chromosome"] == chr]

    # Find indices where intervals start after our end point
    right_idx = np.searchsorted(target_df["Start"], end, side="right")
    # Find indices where intervals end before our start point
    left_idx = np.searchsorted(target_df["End"], begin, side="left")

    # Get the intersecting intervals (those that don't start after end and don't end before begin)
    new_df = target_df[left_idx:right_idx].copy()
    new_df["feature_name"] = feature

    return new_df


def main(target_chrm, target_tissue, org):

    data_path = get_data_path(org)
    target_tissues = load(os.path.join(data_path, "SupportFiles/target_tissues.pkl"))
    target_features = load(os.path.join(data_path, "SupportFiles/target_features.pkl"))

    def func(bed_file, target_chrm):
        parts = bed_file.split("/")
        group = parts[0]  # "Oth"
        tissue = parts[1]  # tissue name
        file_name = parts[2]  # "05.{feature}.AllCell.bed"

        # Parse filename: "05.{feature}.AllCell.bed"
        name_parts = file_name.split(".")
        feature = name_parts[1]  # feature name
        bed_data = pr.read_bed(os.path.join(data_path, f"OMICS/{bed_file}")).df
        bed_data = bed_data[bed_data["Chromosome"] == target_chrm]
        return (tissue, feature, bed_data)

    omics_dir = os.path.join(data_path, "OMICS")
    omics_files = []
    for root, dirs, files in os.walk(omics_dir):
        for file in files:
            if file.endswith(".bed"):
                # Get relative path from omics_dir
                rel_path = os.path.relpath(os.path.join(root, file), omics_dir)
                omics_files.append(rel_path)

    res = [
        func(file, target_chrm)
        for file in omics_files
        if len(file.split("/")) >= 3  # Ensure it has the expected structure
        and file.split("/")[1] in target_tissues
        and file.split("/")[2].split(".")[1] in target_features
    ]

    omics_files = dict()
    for tissue, feature, df in res:
        omics_files[feature] = df

    DNA_features = omics_files
    feature_names = sorted(omics_files.keys())

    intervals = [
        i
        for i in load(os.path.join(data_path, "SupportFiles/all_intervals.pkl")).values.tolist()
        if i[0] == target_chrm and i[-1] == target_tissue
    ]

    for interval in tqdm(intervals):
        loc_tables = []

        for feature in feature_names:
            if feature in DNA_features:
                table = get_subset_table(DNA_features[feature], feature, *(interval[:3]))
                if len(table) > 0:
                    loc_tables.append(table)
        if len(loc_tables) == 0:
            new_table = pd.DataFrame([], columns=["Chromosome", "Start", "End", "feature_name"])
        else:
            new_table = pd.concat(loc_tables)

        # Create the new directory structure
        output_dir = os.path.join(data_path, f"Subtables/omics/{target_tissue}/{target_chrm}")
        os.makedirs(output_dir, exist_ok=True)

        # Save the file with the new naming convention
        output_file = os.path.join(output_dir, f"{interval[1]}_{interval[2]}.pkl")
        pd.to_pickle(new_table, output_file)

    print(f"Finished processing {target_chrm} {target_tissue} {org}")


if __name__ == "__main__":
    print("Starting main function")
    target_chrm = sys.argv[1]
    target_tissue = sys.argv[2]
    org = sys.argv[3]
    with warnings.catch_warnings():
        warnings.simplefilter(action="ignore", category=pd.errors.SettingWithCopyWarning)
        main(target_chrm, target_tissue, org)
