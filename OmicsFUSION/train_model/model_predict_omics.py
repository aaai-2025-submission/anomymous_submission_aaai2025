import argparse
import datetime
import os
import random
import sys
import uuid
from collections import Counter, defaultdict
from itertools import product

import lightning as L
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import wandb
from callbacks import AsyncBatchPredictionWriter
from joblib import Parallel, delayed, dump, load
from lightning.pytorch.callbacks import (
    BatchSizeFinder,
    LearningRateFinder,
    LearningRateMonitor,
    ModelCheckpoint,
    ModelSummary,
)
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.profilers import AdvancedProfiler
from lightning.pytorch.tuner import Tuner
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelBinarizer
from tqdm import tqdm, trange
from utils.dl_utils import *


def _get_rank_info():
    """Return (global_rank, world_size) with sane defaults for single‑GPU runs."""
    return (
        int(os.environ.get("RANK", 0)),
        int(os.environ.get("WORLD_SIZE", 1)),
    )


class BatchPredictionWriter(L.Callback):
    """Save batch‑level predictions **independently on every GPU process**.

    Each rank writes to its own sub‑directory so there is no filesystem contention
    or need for process synchronization.
    """

    def __init__(self, output_root: str, chunk_idx: int):
        super().__init__()
        self.output_root = output_root
        self.chunk_idx = chunk_idx

    def setup(self, trainer, pl_module, stage=None):
        # Create one folder per rank → ../Predictions/rank_0, ../Predictions/rank_1, ...
        global_rank, _ = _get_rank_info()
        # self.rank_dir = os.path.join(self.output_root, f"rank_{global_rank}")
        # os.makedirs(self.rank_dir, exist_ok=True)

    def on_predict_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: torch.nn.Module,
        outputs,
        batch,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        DNA_tokens, DNA_ids, X_batch, avl_vec, interval = batch

        # Map tensor → numpy with dtype cast; skip placeholders gracefully
        save_ops = {
            "recon_x": lambda x: (x.to(torch.float32) * 255.0).cpu().numpy().astype(np.uint8),
            "recon_emb": lambda x: torch.argmax(x, 1).cpu().numpy().astype(np.uint16),
            "latent_x": lambda x: x.cpu().numpy().astype(np.float16),
            "intervals": lambda x: x,  # already CPU / numpy
        }

        data_dict = {}
        for key, out in zip(save_ops.keys(), outputs):
            if out is None:
                continue
            data_dict[key] = save_ops[key](out)

        file_name = f"chunk_{self.chunk_idx}_{uuid.uuid4().hex}.npz"
        print(f"Begin saving {file_name}")
        np.savez(os.path.join(self.output_root, file_name), **data_dict)


def main(args):
    # ----------------------------------------------------------------------
    # 1. Rank / world‑size helpers
    # ----------------------------------------------------------------------
    global_rank, world_size = _get_rank_info()

    if global_rank == 0:
        print(f"[rank {global_rank}/{world_size}] Starting inference on {world_size} GPU(s)")

    # ----------------------------------------------------------------------
    # 2. data‑module for **global** metadata (used to size the model)
    # ----------------------------------------------------------------------
    data_module = OmicsDNADataModule(
        args.org,
        att_seq_len=args.seq_len,
        table_seq_len=args.table_seq_len,
        only_one_tissue=args.only_one_tissue,
        run_attempt=args.run_attempt,
        loader_njobs=args.loader_njobs,
        batch_size=args.batch_size,
        token_len=args.token_len,
    )
    data_module.prepare_data()
    data_module.setup("predict")

    # ----------------------------------------------------------------------
    # 3. Build model / load checkpoint
    # ----------------------------------------------------------------------
    DNA_i_to_w = {
        i: w
        for i, w in enumerate(
            ["<PAD>", "ukn"] + ["".join(p) for p in product(*(args.token_len * ["ACTG"]))]
        )
    }

    def _init_model():
        return AutoEncoder(
            args=args,
            vocab_size=len(DNA_i_to_w),
            input_dim=ceil_pow2(len(data_module.target_features)),
            embed_dim=args.emb_dims,
            latent_dim=args.latent_dims,
            num_layers=args.att_layer_num,
            omics_dropout=args.omics_dropout,
        )

    res_batch_size = args.cpu_count * args.num_nodes
    total_steps = args.max_epoch * len(data_module.predict_dataloader()) // max(res_batch_size, 1)

    if args.checkpoint_load:
        autoencoder = LitAutoEncoder.load_from_checkpoint(
            args.checkpoint_load,
            total_steps=total_steps,
            lr=1e-3,
            args=args,
            model=_init_model(),
        )
    else:
        autoencoder = LitAutoEncoder(
            args=args,
            model=_init_model(),
            total_steps=total_steps,
            lr=1e-3,
        )

    if args.load_model:
        loaded = torch.load(args.load_model, map_location="cpu")
        model_state = autoencoder.model.state_dict()
        if "position_embedding.weight" in loaded and "position_embedding.weight" in model_state:
            model_state["position_embedding.weight"][
                : loaded["position_embedding.weight"].shape[0]
            ] = loaded["position_embedding.weight"]
        autoencoder.model.load_state_dict(model_state)

    # ----------------------------------------------------------------------
    # 4. Trainer – DDP with N GPUs and **no prediction gathering**
    # ----------------------------------------------------------------------
    prediction_writer = BatchPredictionWriter(
        os.path.join("../data", args.org, "Predictions"), args.chunk_idx
    )

    trainer = L.Trainer(
        accelerator="cpu",  # <--- GPU → CPU
        devices=args.cpu_count,  # <--- number of cores you want
        strategy="ddp" if args.cpu_count > 1 else "auto",  # multi-process on CPU
        num_nodes=args.num_nodes,
        logger=False,
        callbacks=[
            ModelCheckpoint(dirpath="checkpoints", every_n_train_steps=100, save_last=True),
            prediction_writer,
            ModelSummary(max_depth=1),
        ],
        gradient_clip_val=0.25,
        log_every_n_steps=10,
        enable_progress_bar=(global_rank == 0),
        precision="32-true",  # <--- 16-mixed is GPU only
    )

    # ----------------------------------------------------------------------
    # 5. Work distribution – each rank processes only its slice of chunks
    # ----------------------------------------------------------------------

    all_intervals = pd.read_pickle(
        f"../data/{args.org}/SupportFiles/full_intervals_{args.seq_len}.pkl"
    )

    all_intervals = all_intervals[
        (all_intervals[0] == "chr1")
        & (all_intervals[3] == "+")
        & (all_intervals[4].isin(["ALL", "Bld", "Bon"]))
    ].values

    chunk_size = int(ceil(len(all_intervals) / args.chunks_total))
    start = args.chunk_idx * chunk_size
    end = start + chunk_size
    chunk = all_intervals[start:end]

    print(
        f"[INFO] Running chunk {args.chunk_idx}/{args.chunks_total - 1} "
        f"({len(chunk)} intervals)"
    )

    print(f"Processing chunk {args.chunk_idx} on rank {global_rank}")

    loc_dm = OmicsDNADataModule(
        args.org,
        att_seq_len=args.seq_len,
        table_seq_len=args.table_seq_len,
        only_one_tissue=args.only_one_tissue,
        run_attempt=args.run_attempt,
        loader_njobs=args.loader_njobs,
        batch_size=args.batch_size,
        token_len=args.token_len,
        sub_seq=chunk,
    )
    loc_dm.prepare_data()
    loc_dm.setup("predict")

    print(f"Began chunk {args.chunk_idx}")

    trainer.predict(
        autoencoder,
        datamodule=loc_dm,
        return_predictions=False,
        ckpt_path="last" if args.to_continue else None,
    )

    print(f"Finished chunk {args.chunk_idx}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Training AE model")

    parser.add_argument("--try_run", help="Add not to log in wandb", action="store_true")
    parser.add_argument("--to_continue", action="store_true")
    parser.add_argument("--path", help="Path to the model", default="models/model_weights/AE.ckpt")
    parser.add_argument("--cpu_count", default=1, type=int)
    parser.add_argument("--max_epoch", default=2, type=int)
    parser.add_argument("--att_layer_num", default=3, type=int)
    parser.add_argument("--emb_dims", default=128, type=int)
    parser.add_argument("--latent_dims", default=256, type=int)
    parser.add_argument("--omics_dropout", default=0.1, type=float)
    parser.add_argument("--try_raw_att", action="store_true")
    parser.add_argument("--batch_size", default=4, type=int)
    parser.add_argument("--precision", default="16-mixed")
    parser.add_argument("--loader_njobs", default=64, type=int)
    parser.add_argument("--num_nodes", default=1, type=int)
    parser.add_argument("--sentence_emb_dist", default=32, type=int)
    parser.add_argument("--sentence_emb_step", default=32, type=int)
    parser.add_argument("--to_profile", action="store_true")
    parser.add_argument("--run_attempt", action="store_true")
    parser.add_argument("--only_one_tissue", action="store_true")
    parser.add_argument("--sentence_model_depth", default=4, type=int)
    parser.add_argument("--omics_model_depth", default=4, type=int)
    parser.add_argument("--token_model_depth", default=6, type=int)
    parser.add_argument("--omics_weight", default=1, type=float)
    parser.add_argument("--tokens_weight", default=1, type=float)
    parser.add_argument("--sentence_weight", default=0.1, type=float)
    parser.add_argument(
        "--project_name", default="EmbeddedDNA", help="Name of the project in WanDB"
    )
    parser.add_argument("--seq_len", default=8192, type=int)
    parser.add_argument("--table_seq_len", default=65536, type=int)
    parser.add_argument("--org", default="hg38", help="Organism to use, currently mm10 or hg38")
    parser.add_argument(
        "--token_len", default=6, help="Number of tokens in one word used in the model", type=int
    )
    parser.add_argument("--model_name", default="")
    parser.add_argument("--load_model", default="")
    parser.add_argument("--checkpoint_load", default="")

    parser.add_argument(
        "--chunk_idx",
        type=int,
        required=True,
        help="Which chunk (0-based) this job should process; pass from $SLURM_ARRAY_TASK_ID",
    )
    parser.add_argument(
        "--chunks_total",
        type=int,
        default=96,
        help="How many chunks the full interval list is split into",
    )

    args = parser.parse_args()

    main(args)
