#!/usr/bin/env python3
"""
Test runner for LitEncoder training procedure tests.

This script runs the comprehensive test suite for the LitEncoder training pipeline
using test_genome data and small model configurations.

Usage:
    python run_lit_encoder_tests.py [options]

Options:
    --verbose, -v: Run tests with verbose output
    --fast, -f: Run only fast tests (skip slow integration tests)
    --basic, -b: Run only basic tests (no data dependencies)
    --comprehensive, -c: Run comprehensive tests (with data dependencies)
    --gpu: Run tests on GPU if available
    --help, -h: Show this help message
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pytest


def setup_environment():
    """Setup the test environment."""
    # Set environment variables for testing
    os.environ["CUDA_VISIBLE_DEVICES"] = "0" if "--gpu" in sys.argv else ""

    print(f"Current working directory: {os.getcwd()}")


def run_tests(args):
    """Run the LitEncoder training tests."""
    test_dir = Path(__file__).parent

    # Determine which test files to run
    test_files = []

    if args.basic:
        basic_test = test_dir / "test_lit_encoder_basic.py"
        if basic_test.exists():
            test_files.append(str(basic_test))
        else:
            print(f"Warning: Basic test file not found at {basic_test}")

    if args.comprehensive:
        comprehensive_test = test_dir / "test_lit_encoder_training.py"
        if comprehensive_test.exists():
            test_files.append(str(comprehensive_test))
        else:
            print(f"Warning: Comprehensive test file not found at {comprehensive_test}")

    # If no specific test type specified, run basic tests by default
    if not test_files:
        basic_test = test_dir / "test_lit_encoder_basic.py"
        if basic_test.exists():
            test_files.append(str(basic_test))
        else:
            print("Error: No test files found")
            return 1

    # Build pytest arguments
    pytest_args = test_files + [
        "-v" if args.verbose else "",
        "--tb=short",
        "--durations=10",
        "--maxfail=5",
    ]

    # Add markers for fast tests if requested
    if args.fast:
        pytest_args.extend(["-m", "not slow"])

    # Filter out empty strings
    pytest_args = [arg for arg in pytest_args if arg]

    print(f"Running tests with args: {' '.join(pytest_args)}")
    print("=" * 60)

    # Run pytest
    result = pytest.main(pytest_args)

    return result


def main():
    """Main function to parse arguments and run tests."""
    parser = argparse.ArgumentParser(
        description="Run LitEncoder training procedure tests",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python run_lit_encoder_tests.py                    # Run basic tests (default)
    python run_lit_encoder_tests.py -v                 # Run with verbose output
    python run_lit_encoder_tests.py --basic            # Run only basic tests
    python run_lit_encoder_tests.py --comprehensive    # Run comprehensive tests
    python run_lit_encoder_tests.py --fast             # Run only fast tests
    python run_lit_encoder_tests.py --gpu              # Run on GPU
    python run_lit_encoder_tests.py -b -c              # Run both basic and comprehensive
        """,
    )

    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Run tests with verbose output"
    )

    parser.add_argument(
        "-f",
        "--fast",
        action="store_true",
        help="Run only fast tests (skip slow integration tests)",
    )

    parser.add_argument(
        "-b", "--basic", action="store_true", help="Run only basic tests (no data dependencies)"
    )

    parser.add_argument(
        "-c",
        "--comprehensive",
        action="store_true",
        help="Run comprehensive tests (with data dependencies)",
    )

    parser.add_argument("--gpu", action="store_true", help="Run tests on GPU if available")

    args = parser.parse_args()

    # Setup environment
    setup_environment()

    # Run tests
    result = run_tests(args)

    # Print summary
    print("=" * 60)
    if result == 0:
        print("✅ All tests passed!")
    else:
        print(f"❌ Tests failed with exit code {result}")

    return result


if __name__ == "__main__":
    sys.exit(main())
