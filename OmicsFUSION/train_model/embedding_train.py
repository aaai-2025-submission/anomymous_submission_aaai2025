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
import wandb
from joblib import dump, load
from lightning.pytorch.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
    ModelSummary,
)
from lightning.pytorch.loggers import WandbLogger

# Local imports
from src.data_utils import RandomOmicsDNADataModule
from src.dl_utils import LitEncoder, EncoderOnly, ceil_pow2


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
    file_handler = logging.FileHandler(f'outputs/logs/embedding_training_rank-{global_rank}_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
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
    Main training function for embedding models using LitEncoder and RandomOmicsDNADataModule.
    
    This function handles:
    - Data module setup with random interval generation
    - Model initialization (EncoderOnly with LitEncoder wrapper)
    - Training loop with PyTorch Lightning
    - Model checkpointing and logging
    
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

    print(f"Global rank: {global_rank}")
    
    # Setup logging
    logger = setup_logging(global_rank, getattr(logging, args.log_level.upper()))
    
    if global_rank == 0:
        logger.info("=" * 80)
        logger.info("Starting embedding training function")
        logger.info(f"Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"Global rank: {global_rank}")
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

    # Initialize data module with random interval generation
    if global_rank == 0:
        logger.info("Initializing RandomOmicsDNADataModule...")
    
    data_module = RandomOmicsDNADataModule(
        org=args.org,
        att_seq_len=args.seq_len,
        table_seq_len=args.table_seq_len,
        only_one_tissue=args.only_one_tissue,
        run_attempt=args.run_attempt,
        loader_njobs=args.loader_njobs,
        batch_size=args.batch_size,
        token_len=args.token_len,
        train_size=args.train_size,
        test_size=args.test_size,
        val_size=args.val_size,
        test_seed=args.test_seed,
        tissues=args.tissues,
        embedding_window=args.embedding_window,
        blacklist=args.blacklist,
        enable_omics_sampling=args.enable_omics_sampling,
        exclude_chrM=True
    )

    if global_rank == 0:
        logger.info("Preparing data module...")
    
    data_module.prepare_data()
    data_module.setup("fit")
    data_module.setup("test")

    if global_rank == 0:
        logger.info("Data module setup completed")
        logger.info(f"Target features count: {len(data_module.target_features)}")
        logger.info(f"Train dataloader length: {len(data_module.train_dataloader())}")
        logger.info(f"Val dataloader length: {len(data_module.val_dataloader())}")
        if hasattr(data_module, 'test_dataloader'):
            logger.info(f"Test dataloader length: {len(data_module.test_dataloader())}")
        
        # Log data loading configuration
        logger.info("Data loading configuration:")
        logger.info(f"  - Batch size: {args.batch_size}")
        logger.info(f"  - Loader workers: {args.loader_njobs}")
        logger.info(f"  - Sequence length: {args.seq_len}")
        logger.info(f"  - Table sequence length: {args.table_seq_len}")
        logger.info(f"  - Embedding window: {args.embedding_window}")
        logger.info(f"  - Tissues: {args.tissues}")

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
        logger.info(f"First 10 vocabulary items: {list(DNA_i_to_w.items())[:10]}")

    # Initialize Weights & Biases logging
    wandb_logger = None
    if global_rank == 0 and not args.try_run:
        logger.info("Initializing Weights & Biases logging...")
        try:
            wandb.init(
                name=f"embedding_{args.org}_{str(args.latent_dims)}_{args.embedding_window}",
                id=load("last_embedding_wandb.run.id.pkl") if args.to_continue else None,
                resume="allow",
                project=args.project_name,
                save_code=True,
                tags=[f"dims_{str(args.latent_dims)}", args.org, "embedding", "encoder_only"],
                notes=str(args),
                config=vars(args),
            )
            dump(wandb.run.id, "last_embedding_wandb.run.id.pkl")
            logger.info(f"Wandb initialized with run ID: {wandb.run.id}")
            
            # Create wandb logger only on main node
            wandb_logger = WandbLogger(
                project=args.project_name,
                save_code=True,
            )
        except Exception as e:
            logger.error(f"Failed to initialize Wandb: {e}")
    elif global_rank == 0 and args.try_run:
        logger.info("Skipping Wandb initialization for trial run")
    else:
        # Non-main nodes or try_run mode - no wandb logging
        if global_rank != 0:
            logger.info(f"Node {global_rank}: Skipping wandb initialization (only main node logs)")

    # Setup callbacks
    if global_rank == 0:
        logger.info("Setting up training callbacks...")
    
    lr_monitor = LearningRateMonitor(logging_interval="step")

    checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints/embedding",
        every_n_train_steps=100,
        filename=args.model_name + "_embedding_{epoch}",
        verbose=True,
        save_last=True,
    )

    # Calculate training parameters
    accumulate_grad_batches = max(
        16 * 4 * 4 // (args.gpu_count * args.num_nodes * args.batch_size), 1
    )
    res_batch_size = args.gpu_count * args.num_nodes
    total_steps = args.max_epoch * len(data_module.train_dataloader()) // res_batch_size

    if global_rank == 0:
        logger.info("Training parameters calculated:")
        logger.info(f"  - Accumulate grad batches: {accumulate_grad_batches}")
        logger.info(f"  - Effective batch size: {res_batch_size}")
        logger.info(f"  - Total training steps: {total_steps}")

    # Create EncoderOnly model
    if global_rank == 0:
        logger.info("Creating EncoderOnly model...")
        logger.info("Model configuration:")
        logger.info(f"  - Vocabulary size: {len(DNA_i_to_w)}")
        logger.info(f"  - Input dimension: {ceil_pow2(len(data_module.target_features))}")
        logger.info(f"  - Embedding dimension: {args.emb_dims}")
        logger.info(f"  - Latent dimension: {args.latent_dims}")
        logger.info(f"  - Number of layers: {args.att_layer_num}")
        logger.info(f"  - Omics dropout: {args.omics_dropout}")

    encoder_model = EncoderOnly(
        args=args,
        vocab_size=len(DNA_i_to_w),
        input_dim=ceil_pow2(len(data_module.target_features)),
        embed_dim=args.emb_dims,
        latent_dim=args.latent_dims,
        num_layers=args.att_layer_num,
        omics_dropout=args.omics_dropout,
        use_conv_next=args.use_conv_next,
    )

    # Count model parameters
    if global_rank == 0:
        total_params = sum(p.numel() for p in encoder_model.parameters())
        trainable_params = sum(p.numel() for p in encoder_model.parameters() if p.requires_grad)
        logger.info(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")

    # Always create a new LitEncoder instance
    if global_rank == 0:
        logger.info("Creating LitEncoder wrapper...")
        logger.info(f"  - Learning rate: {args.learning_rate}")
        logger.info(f"  - Total steps: {total_steps}")
        logger.info(f"  - Masking enabled: {args.to_mask}")

    lit_encoder = LitEncoder(
        args=args,
        model=encoder_model,
        total_steps=total_steps,
        lr=args.learning_rate,
        to_mask=args.to_mask,
    )

    # Load model weights if specified
    if args.model_weights_path != "":
        if global_rank == 0:
            logger.info(f"Loading model weights from {args.model_weights_path}")
        
        try:
            loaded_dict = torch.load(args.model_weights_path, map_location="cpu")
            model_dict = lit_encoder.model.state_dict()

            # The saved state dict may have keys prefixed with 'model.'
            # if it was saved from a LitEncoder instance.
            # We need to remove this prefix to match the keys of lit_encoder.model.
            corrected_loaded_dict = {
                k.replace("model.encoder", "encoder", 1): v
                for k, v in loaded_dict.items()
            }

            # Load compatible weights
            compatible_dict = {k: v for k, v in corrected_loaded_dict.items() if k in model_dict}
            print("Number of loaded weights:", len(loaded_dict))
            print("Number of compatible weights:", len(compatible_dict))
            model_dict.update(compatible_dict)
            lit_encoder.model.load_state_dict(model_dict)

            # Freeze loaded weights if requested
            if args.freeze_loaded_weights:
                frozen_count = 0
                for name, param in lit_encoder.model.named_parameters():
                    if name in compatible_dict:
                        param.requires_grad = False
                        frozen_count += 1
                
                if global_rank == 0:
                    logger.info(f"Frozen {frozen_count} loaded parameters")
                    logger.info("Loaded weights are now frozen and will not be updated during training")

            if global_rank == 0:
                logger.info(f"Successfully loaded {len(compatible_dict)} compatible weights from {args.model_weights_path}")
                if args.freeze_loaded_weights:
                    total_params = sum(1 for _ in lit_encoder.model.parameters())
                    trainable_params = sum(1 for p in lit_encoder.model.parameters() if p.requires_grad)
                    logger.info(f"Model now has {trainable_params}/{total_params} trainable parameters")
        except Exception as e:
            if global_rank == 0:
                logger.error(f"Failed to load model weights: {e}")
                raise

    # Custom callback for periodic model saving
    class EmbeddingCallback(L.Callback):
        def __init__(self, step_frequency=1000, logger=None):
            super().__init__()
            self.step_frequency = step_frequency
            self.logger = logger
            self.last_save_step = 0

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            global_step = trainer.global_step
            if global_step % self.step_frequency == 0 and global_step != self.last_save_step:
                self.last_save_step = global_step
                
                if self.logger:
                    self.logger.info(f"Embedding callback triggered at step {global_step}")
                    
                    # Log memory usage
                    if torch.cuda.is_available():
                        gpu_memory_allocated = torch.cuda.memory_allocated() / (1024**3)
                        gpu_memory_reserved = torch.cuda.memory_reserved() / (1024**3)
                        self.logger.info(f"GPU memory - Allocated: {gpu_memory_allocated:.2f} GB, Reserved: {gpu_memory_reserved:.2f} GB")
                    
                    # Log training metrics if available
                    if hasattr(pl_module, 'training_step_outputs') and pl_module.training_step_outputs:
                        latest_loss = pl_module.training_step_outputs[-1] if isinstance(pl_module.training_step_outputs, list) else pl_module.training_step_outputs
                        if isinstance(latest_loss, dict) and 'loss' in latest_loss:
                            self.logger.info(f"Current training loss: {latest_loss['loss']:.4f}")
                
                current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                filename = f"models/model_weights/embedding_{args.model_name}_weights_{current_time}.pth"
                
                # Create directory if it doesn't exist
                os.makedirs(os.path.dirname(filename), exist_ok=True)
                
                try:
                    torch.save(pl_module.state_dict(), filename)
                    if self.logger:
                        self.logger.info(f"Embedding model saved to {filename}")
                        
                        # Log file size
                        file_size = os.path.getsize(filename) / (1024**2)  # MB
                        self.logger.info(f"Model file size: {file_size:.2f} MB")
                except Exception as e:
                    if self.logger:
                        self.logger.error(f"Failed to save model at step {global_step}: {e}")

        def on_train_epoch_end(self, trainer, pl_module):
            if self.logger:
                epoch = trainer.current_epoch
                self.logger.info(f"Completed training epoch {epoch}")
                
                # Log epoch summary
                if hasattr(trainer, 'log_dict'):
                    logs = trainer.log_dict
                    if logs:
                        self.logger.info(f"Epoch {epoch} metrics: {logs}")

    # Create tmp directory if it doesn't exist
    os.makedirs("tmp/embedding", exist_ok=True)
    os.makedirs("models/model_weights", exist_ok=True)

    if global_rank == 0:
        logger.info("Initializing PyTorch Lightning trainer...")
        logger.info("Trainer configuration:")
        logger.info(f"  - Default root dir: tmp/embedding")
        logger.info(f"  - Accumulate grad batches: {accumulate_grad_batches}")
        logger.info(f"  - Precision: {args.precision}")
        logger.info(f"  - Max epochs: {args.max_epoch}")
        logger.info(f"  - Accelerator: gpu")
        logger.info(f"  - Devices: {args.gpu_count}")
        logger.info(f"  - Strategy: {'ddp' if args.gpu_count > 1 else 'auto'}")
        logger.info(f"  - Num nodes: {args.num_nodes}")
        logger.info(f"  - Check val every n epoch: 10")
        logger.info(f"  - Gradient clip val: 0.25")
        logger.info(f"  - Log every n steps: 10")
        logger.info(f"  - Wandb logging: {'enabled' if wandb_logger is not None else 'disabled'}")

    # Initialize trainer
    trainer = L.Trainer(
        default_root_dir="tmp/embedding",
        accumulate_grad_batches=accumulate_grad_batches,
        precision=args.precision,
        max_epochs=args.max_epoch,
        logger=wandb_logger,  # Will be None for non-main nodes
        accelerator="gpu",
        devices=args.gpu_count,
        strategy="ddp" if args.gpu_count > 1 else "auto",
        num_nodes=args.num_nodes,
        check_val_every_n_epoch=10,  # More frequent validation for embedding training
        callbacks=[
            lr_monitor,
            checkpoint_callback,
            EmbeddingCallback(step_frequency=args.save_frequency, logger=logger if global_rank == 0 else None),
            ModelSummary(max_depth=1),
        ],
        gradient_clip_val=0.25,
        log_every_n_steps=10,
        enable_progress_bar=(global_rank == 0),
        use_distributed_sampler=False,
    )

    if global_rank == 0:
        logger.info("Starting embedding training...")

    # Start training
    if args.max_epoch:
        try:
            trainer.fit(
                lit_encoder, 
                datamodule=data_module, 
                ckpt_path="last" if args.to_continue else None
            )
            if global_rank == 0:
                logger.info("Training completed successfully")
        except Exception as e:
            if global_rank == 0:
                logger.error(f"Training failed with error: {e}")
                raise

    # Test the model
    if args.run_test:
        if global_rank == 0:
            logger.info("Running model testing...")
        try:
            test_results = trainer.test(lit_encoder, datamodule=data_module)
            if global_rank == 0:
                logger.info(f"Test results: {test_results}")
        except Exception as e:
            if global_rank == 0:
                logger.error(f"Testing failed with error: {e}")
                raise

    # Final model save
    if global_rank == 0:
        logger.info("Saving final model...")
        current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"models/embedding_{args.model_name}_final_{current_time}.pth"
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        
        torch.save(lit_encoder.state_dict(), filename)
        logger.info(f"Final embedding model saved to {filename}")
        
        # Training summary
        end_time = datetime.datetime.now()
        training_duration = end_time - start_time
        logger.info("=" * 80)
        logger.info("TRAINING SUMMARY")
        logger.info("=" * 80)
        logger.info(f"Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"End time: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"Total duration: {training_duration}")
        logger.info(f"Organism: {args.org}")
        logger.info(f"Model name: {args.model_name}")
        logger.info(f"Final model saved to: {filename}")
        logger.info(f"Checkpoints saved to: checkpoints/embedding/")
        logger.info(f"Logs saved to: outputs/logs/")
        if not args.try_run:
            logger.info(f"Wandb project: {args.project_name}")
        logger.info("=" * 80)
        logger.info("Embedding training process completed successfully")
        logger.info("=" * 80)


def parse_args():
    """Parse command line arguments for embedding training."""
    parser = argparse.ArgumentParser(description="Train embedding models with LitEncoder")
    
    # Model configuration
    parser.add_argument("--org", type=str, required=True, help="Organism name")
    parser.add_argument("--model_name", type=str, default="embedding_model", help="Model name")
    parser.add_argument("--project_name", type=str, default="HyenaEmbedding", help="Wandb project name")
    
    # Architecture parameters
    parser.add_argument("--emb_dims", type=int, default=256, help="Embedding dimensions")
    parser.add_argument("--latent_dims", type=int, default=512, help="Latent dimensions")
    parser.add_argument("--att_layer_num", type=int, default=6, help="Number of attention layers")
    parser.add_argument("--omics_dropout", type=float, default=0.1, help="Omics dropout rate")
    parser.add_argument("--token_len", type=int, default=6, help="Token length")
    parser.add_argument("--use_conv_next", action="store_true", help="Use ConvNext")
    parser.add_argument("--conv_next_depth", type=int, default=5, help="Number of ConvNeXt blocks for strand-specific processing")
    parser.add_argument("--freeze_loaded_weights", action="store_true", help="Freeze loaded weights during training")
    
    # Training parameters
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
    
    # Training options
    parser.add_argument("--to_mask", action="store_true", help="Apply masking during training")
    parser.add_argument("--try_run", action="store_true", help="Trial run without logging")
    parser.add_argument("--to_continue", action="store_true", help="Continue from last checkpoint")
    parser.add_argument("--run_attempt", action="store_true", help="Run attempt flag")
    parser.add_argument("--only_one_tissue", action="store_true", help="Use only one tissue")
    parser.add_argument("--run_test", action="store_true", help="Run test after training")
    parser.add_argument("--try_raw_att", action="store_true", help="Use raw attention")
    parser.add_argument("--enable_omics_sampling", action="store_true", help="Enable omics sampling")
    
    # File paths
    parser.add_argument("--model_weights_path", type=str, default="", help="Path to pre-trained model weights")
    
    # Misc
    parser.add_argument("--tissues", type=str, nargs="+", default=["ALL"], help="Tissues to use")
    parser.add_argument("--save_frequency", type=int, default=1000, help="Model save frequency")
    parser.add_argument("--log_level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"], 
                       help="Logging level")
    
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args) 