import os
import sys

import pytest

# Add the project root to the Python path for relative imports to work
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)


@pytest.fixture(scope="session", autouse=True)
def setup_test_environment():
    """Setup test environment with test_genome data for all tests in this folder.

    This fixture runs automatically once before all tests in the session.
    """
    from src.data_preparation.interval_preparator import process_genome

    # Create test data directory structure
    test_data_path = os.path.join("data", "test_genome")
    os.makedirs(test_data_path, exist_ok=True)

    # Process test genome to create necessary data files
    process_genome("test_genome")

    return test_data_path
