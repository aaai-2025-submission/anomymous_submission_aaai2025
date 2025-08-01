#!/usr/bin/env python
# coding: utf-8

import sys
import os
# Add the project root to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import argparse
import datetime
import logging
try:
    import psutil
except ImportError:
    psutil = None
from itertools import product

import lightning as L
import torch
from joblib import dump, load
from lightning.pytorch.callbacks import ModelSummary
import numpy as np
import pickle

# Local imports
from src.data_utils import RandomOmicsDNADataModule
from src.dl_utils import LitEncoder, EncoderOnly, ceil_pow2
import pandas as pd

def load_benchmark_data(benchmark_data_path):
    # list all folder recursively in the benchmark data path
    subfolders = []
    for root, dirs, files in os.walk(benchmark_data_path):
        for d in dirs:
            subfolders.append(os.path.join(root, d))

    data_list = []
    for subfolder in subfolders:
        # if subfolder don't have train.bed, skip
        if not os.path.exists(os.path.join(subfolder, "train.bed")):
            continue
        train_path = os.path.join(subfolder, "train.bed")
        test_path = os.path.join(subfolder, "test.bed")
        train_data = pd.read_csv(train_path, sep="\t")
        test_data = pd.read_csv(test_path, sep="\t")
        # # if subfolder have dev.bed load it and concat it with train data
        # if os.path.exists(os.path.join(subfolder, "dev.bed")):
        #     dev_path = os.path.join(subfolder, "dev.bed")
        #     dev_data = pd.read_csv(dev_path, sep="\t")
        #     train_data = pd.concat([train_data, dev_data])
        data_list.append((subfolder[len(benchmark_data_path) + 1:], train_data, test_data))
    return data_list

def setup_logging(global_rank, log_level=logging.INFO):
    """Setup logging configuration for the training process."""
    # All ranks will execute this to ensure logging is configured.
    # Logs will be written to separate files per rank.
    os.makedirs("outputs/logs", exist_ok=True)

    # Define log format, including rank.
    log_format = f'%(asctime)s - RANK {global_rank} - %(name)s - %(levelname)s - %(message)s'
    formatter = logging.Formatter(log_format)

    # Get the root logger.
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # Remove any existing handlers to avoid duplicates.
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # Add a file handler for each rank.
    # The timestamp in the filename will differ slightly between processes,
    # but it helps to group logs from the same run.
    file_handler = logging.FileHandler(f'outputs/logs/embedding_prediction_rank-{global_rank}_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    # To keep console output clean, only log to stdout on rank 0.
    if global_rank == 0:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        root_logger.addHandler(stream_handler)

    return logging.getLogger(__name__)


def main(args):
    """
    Main prediction function for embedding models using LitEncoder and RandomOmicsDNADataModule.
    
    This function handles:
    - Data module setup with benchmark data
    - Model initialization (EncoderOnly with LitEncoder wrapper)
    - Prediction loop with PyTorch Lightning
    - Saving predictions
    
    Args:
        args: Argument parser containing all configuration parameters
    """
    start_time = datetime.datetime.now()
    
    global_rank = int(
        os.environ.get("SLURM_PROCID")
        or os.environ.get("RANK")
        or os.environ.get("LOCAL_RANK")
        or 0
    )

    # Setup logging
    logger = setup_logging(global_rank, getattr(logging, args.log_level.upper()))
    
    if global_rank == 0:
        logger.info("=" * 80)
        logger.info("Starting embedding prediction function")
        logger.info(f"Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"Arguments: {vars(args)}")
        logger.info("=" * 80)

    # Log system information
    if global_rank == 0:
        logger.info(f"PyTorch version: {torch.__version__}")
        logger.info(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            logger.info(f"CUDA device count: {torch.cuda.device_count()}")
            logger.info(f"Current CUDA device: {torch.cuda.current_device()}")
            logger.info(f"CUDA device name: {torch.cuda.get_device_name()}")
        
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                gpu_memory = torch.cuda.get_device_properties(i).total_memory / (1024**3)
                logger.info(f"GPU {i} memory: {gpu_memory:.2f} GB")

    # Load benchmark data
    if not args.benchmark_data_path:
        logger.error("Benchmark data path is required for prediction.")
        return
        
    benchmark_datasets = load_benchmark_data(args.benchmark_data_path)
    if global_rank == 0:
        logger.info(f"Loaded {len(benchmark_datasets)} benchmark datasets.")

    if global_rank == 0:
        logger.info("Creating DNA vocabulary...")

    # Create vocabulary for DNA tokens
    DNA_i_to_w = {
        i: word
        for i, word in enumerate(
            ["<PAD>", "ukn"] + ["".join(i) for i in product(*(args.token_len * ["ACTG"]))]
        )
    }

    if global_rank == 0:
        logger.info(f"DNA vocabulary size: {len(DNA_i_to_w)}")

    # Create EncoderOnly model
    if global_rank == 0:
        logger.info("Creating EncoderOnly model...")

    encoder_model = EncoderOnly(
        args=args,
        vocab_size=len(DNA_i_to_w),
        input_dim=1024 if args.org == "hg38" else 512,
        embed_dim=args.emb_dims,
        latent_dim=args.latent_dims,
        num_layers=args.att_layer_num,
        omics_dropout=args.omics_dropout,
        use_conv_next=args.use_conv_next,
    )
    
    lit_encoder = LitEncoder(
        args=args,
        model=encoder_model,
        total_steps=1, # Not used in prediction
        lr=args.learning_rate, # Not used in prediction
        to_mask=False, # Not used in prediction
    )

    # Load model weights
    if args.model_weights_path and os.path.exists(args.model_weights_path):
        if global_rank == 0:
            logger.info(f"Loading model weights from {args.model_weights_path}")
        try:
            if args.model_weights_path.endswith(".ckpt"):
                # DDP models need careful loading from a checkpoint
                loaded_state_dict = torch.load(args.model_weights_path, map_location=torch.device('cpu'))['state_dict']
            else:
                # Load from a raw state_dict (.pth file)
                loaded_state_dict = torch.load(args.model_weights_path, map_location=torch.device('cpu'))

            lit_encoder.load_state_dict(loaded_state_dict)
            if global_rank == 0:
                logger.info(f"Successfully loaded model weights from {args.model_weights_path}")
        except Exception as e:
            if global_rank == 0:
                logger.error(f"Failed to load model weights: {e}")
            raise
    else:
        logger.error("Model weights path is required for prediction.")
        return

    # Initialize trainer
    trainer = L.Trainer(
        default_root_dir="tmp/embedding_prediction",
        precision=args.precision,
        accelerator="gpu",
        devices=args.gpu_count,
        strategy="ddp" if args.gpu_count > 1 else "auto",
        num_nodes=args.num_nodes,
        callbacks=[ModelSummary(max_depth=1)],
        logger=False, # Disable lightning logging
        enable_progress_bar=(global_rank == 0),
        use_distributed_sampler=False,
    )
    
    output_dir = "outputs/predictions"
    os.makedirs(output_dir, exist_ok=True)

    for name, train_df, test_df in benchmark_datasets:
        if os.path.exists(os.path.join(output_dir, f"{name.replace('/', '_')}_predictions.pkl")):
            logger.info(f"Skipping {name} because it already exists")
            continue

        if global_rank == 0:
            logger.info(f"Processing benchmark: {name}")

        data_module = RandomOmicsDNADataModule(
            org=args.org,
            att_seq_len=args.seq_len,
            table_seq_len=args.table_seq_len,
            only_one_tissue=args.only_one_tissue,
            run_attempt=args.run_attempt,
            loader_njobs=args.loader_njobs,
            batch_size=args.batch_size,
            token_len=args.token_len,
            train_df=train_df,
            test_df=test_df,
            test_seed=args.test_seed,
            tissues=["ALL"],
            embedding_window=args.embedding_window,
            blacklist=args.blacklist,
            enable_omics_sampling=args.enable_omics_sampling,
            exclude_chrM=True
        )

        # Prepare data once to load target_features, etc. without generating intervals
        data_module.prepare_data()
        data_module.setup("predict")
        
        # Run prediction
        predictions, left_intervals, right_intervals = zip(*trainer.predict(lit_encoder, datamodule=data_module))

        predictions = np.asanyarray(torch.cat(predictions).cpu().numpy())
        left_intervals = np.concatenate(left_intervals)
        right_intervals = np.concatenate(right_intervals)

        if global_rank == 0:
            #Save predictions and intervals
            prediction_filename = os.path.join(output_dir, f"{name.replace('/', '_')}_predictions.pkl")
            with open(prediction_filename, "wb") as f:
                pickle.dump(predictions, f)
            logger.info(f"Saved predictions for {name} to {prediction_filename}")

    if global_rank == 0:
        end_time = datetime.datetime.now()
        duration = end_time - start_time
        logger.info("=" * 80)
        logger.info("PREDICTION SUMMARY")
        logger.info("=" * 80)
        logger.info(f"Total duration: {duration}")
        logger.info(f"Predictions saved to: {output_dir}")
        logger.info("=" * 80)
        logger.info("Embedding prediction process completed successfully")
        logger.info("=" * 80)

def parse_args():
    """Parse command line arguments for embedding training."""
    parser = argparse.ArgumentParser(description="Run predictions with a trained LitEncoder model")
    
    # Model configuration
    parser.add_argument("--org", type=str, required=True, help="Organism name")
    parser.add_argument("--model_name", type=str, default="embedding_model", help="Model name")
    
    # Architecture parameters
    parser.add_argument("--emb_dims", type=int, default=256, help="Embedding dimensions")
    parser.add_argument("--latent_dims", type=int, default=512, help="Latent dimensions")
    parser.add_argument("--att_layer_num", type=int, default=6, help="Number of attention layers")
    parser.add_argument("--omics_dropout", type=float, default=0.1, help="Omics dropout rate")
    parser.add_argument("--token_len", type=int, default=6, help="Token length")
    parser.add_argument("--use_conv_next", action="store_true", help="Use ConvNext")
    parser.add_argument("--conv_next_depth", type=int, default=5, help="Number of ConvNeXt blocks for strand-specific processing")
    parser.add_argument("--freeze_loaded_weights", action="store_true", help="Freeze loaded weights during training")
    
    # Training parameters (some may be needed by model constructor)
    parser.add_argument("--learning_rate", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--max_epoch", type=int, default=50, help="Maximum epochs")
    parser.add_argument("--precision", type=str, default="16-mixed", help="Training precision")
    parser.add_argument("--blacklist", type=str, default=None, help="Blacklist file path")
    
    # Data parameters
    parser.add_argument("--seq_len", type=int, default=8192, help="Sequence length")
    parser.add_argument("--table_seq_len", type=int, default=65536, help="Table sequence length")
    parser.add_argument("--embedding_window", type=int, default=1024, help="Embedding window size")
    parser.add_argument("--train_size", type=int, default=10000, help="Training set size")
    parser.add_argument("--test_size", type=int, default=1000, help="Test set size")
    parser.add_argument("--val_size", type=int, default=1000, help="Validation set size")
    parser.add_argument("--test_seed", type=int, default=42, help="Test seed for reproducibility")
    
    # System parameters
    parser.add_argument("--gpu_count", type=int, default=1, help="Number of GPUs")
    parser.add_argument("--num_nodes", type=int, default=1, help="Number of nodes")
    parser.add_argument("--loader_njobs", type=int, default=4, help="Number of loader workers")
    
    # Training options (some may be needed by model constructor)
    parser.add_argument("--to_mask", action="store_true", help="Apply masking during training")
    parser.add_argument("--try_run", action="store_true", help="Trial run without logging")
    parser.add_argument("--to_continue", action="store_true", help="Continue from last checkpoint")
    parser.add_argument("--run_attempt", action="store_true", help="Run attempt flag")
    parser.add_argument("--only_one_tissue", action="store_true", help="Use only one tissue")
    parser.add_argument("--run_test", action="store_true", help="Run test after training")
    parser.add_argument("--try_raw_att", action="store_true", help="Use raw attention")
    parser.add_argument("--enable_omics_sampling", action="store_true", help="Enable omics sampling")
    
    # File paths
    parser.add_argument("--model_weights_path", type=str, required=True, help="Path to pre-trained model weights (.ckpt or .pth file)")
    parser.add_argument("--benchmark_data_path", type=str, required=True, help="Path to benchmark data directory")
    
    # Misc
    parser.add_argument("--tissues", type=str, nargs="+", default=["ALL"], help="Tissues to use")
    parser.add_argument("--save_frequency", type=int, default=1000, help="Model save frequency")
    parser.add_argument("--log_level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"], 
                       help="Logging level")
    
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args) 