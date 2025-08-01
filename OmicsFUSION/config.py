# Standard library imports
import logging
from pathlib import Path

# Third-party imports
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# Constants
UKN_TOKEN = 1

# Hyperparameters
HYPERPARAMETERS = {
    "window_sizes": {
        "standard": {"W": 2**17, "W_gens": [2**9, 2**13, 2**16]},
        "test": {"W": 2**14, "W_gens": [2**12, 2**14]},
    },
    "parallel_processing": {
        "standard": -1,  # Use all available cores
        "test": 1,  # Use single core for test genome
    },
    "omics_processing": {"n_jobs": 40},  # Number of parallel jobs for omics processing
    "interval_processing": {
        "all_intervals": {"N": 200},  # Number of regions for all intervals
        "full_intervals": {"N": 1000},  # Number of regions for full intervals
    },
    "train_test_split": {"test_size": 0.1, "random_seed": 42},
    "feature_thresholds": {
        "min_tissue_count": 50,  # Minimum number of features per tissue
        "min_feature_count": 3,  # Minimum number of tissues per feature
    },
    "feature_filtering": {
        "excluded_features": {"Epitope_tags"},  # Features to exclude from processing
    },
}

# Genome configurations
GENOME_CONFIGS = {
    "hg38": {
        "dna_lens": {
            "chr1": 248956422,
            "chr2": 242193529,
            "chr3": 198295559,
            "chr4": 190214555,
            "chr5": 181538259,
            "chr6": 170805979,
            "chr7": 159345973,
            "chr8": 145138636,
            "chr9": 138394717,
            "chr10": 133797422,
            "chr11": 135086622,
            "chr12": 133275309,
            "chr13": 114364328,
            "chr14": 107043718,
            "chr15": 101991189,
            "chr16": 90338345,
            "chr17": 83257441,
            "chr18": 80373285,
            "chr19": 58617616,
            "chr20": 64444167,
            "chr21": 46709983,
            "chr22": 50818468,
            "chrX": 156040895,
            "chrY": 57227415,
            "chrM": 16569,
        },
        "chroms": [f"chr{i}" for i in list(range(1, 23)) + ["X", "Y", "M"]],
    },
    "mm10": {
        "dna_lens": {
            "chr1": 195471971,
            "chr2": 182113224,
            "chr3": 160039680,
            "chr4": 156508116,
            "chr5": 151834684,
            "chr6": 149736546,
            "chr7": 145441459,
            "chr8": 129401213,
            "chr9": 124595110,
            "chr10": 130694993,
            "chr11": 122082543,
            "chr12": 120129022,
            "chr13": 120421639,
            "chr14": 124902244,
            "chr15": 104043685,
            "chr16": 98207768,
            "chr17": 94987271,
            "chr18": 90702639,
            "chr19": 61431566,
            "chrM": 16299,
            "chrX": 171031299,
            "chrY": 91744698,
        },
        "chroms": [f"chr{i}" for i in list(range(1, 20)) + ["X", "Y", "M"]],
    },
    "test_genome": {"dna_lens": {"chr1": 1000000}, "chroms": ["chr1"]},
}

# Legacy dna_lens dictionary for backward compatibility
dna_lens = {
    "hg38": GENOME_CONFIGS["hg38"]["dna_lens"],
    "mm10": GENOME_CONFIGS["mm10"]["dna_lens"],
    "test_genome": GENOME_CONFIGS["test_genome"]["dna_lens"],
}


def get_project_root() -> Path:
    """
    Get the project root directory by searching for common project markers.
    Walks up the directory tree from the current file location until it finds
    a directory containing typical project root indicators.

    Returns:
        Path: Path to the project root directory

    Raises:
        RuntimeError: If no project root can be found
    """
    # Common markers that indicate a project root
    project_markers = {
        ".git",  # Git repository
        "pyproject.toml",  # Python project configuration
        "setup.py",  # Python setup script
        "requirements.txt",  # Python dependencies
        "Pipfile",  # Pipenv
        "poetry.lock",  # Poetry
        ".gitignore",  # Git ignore file
        "README.md",  # Project documentation
        "README.rst",  # Alternative documentation format
    }

    # Start from the directory containing this file
    current_path = Path(__file__).parent.absolute()

    # Walk up the directory tree
    for parent in [current_path] + list(current_path.parents):
        # Check if any project markers exist in this directory
        if any((parent / marker).exists() for marker in project_markers):
            return parent

    # If no markers found, fall back to a reasonable default
    # This handles edge cases where markers might not be present
    return current_path.parent if current_path.name == "src" else current_path


def get_data_path(org: str, *path_parts: str) -> Path:
    """
    Get the full path to a data file or directory.

    Args:
        org (str): Organism name
        *path_parts: Additional path components

    Returns:
        Path: Full path to the requested data location
    """
    return get_project_root() / "data" / org / Path(*path_parts)
