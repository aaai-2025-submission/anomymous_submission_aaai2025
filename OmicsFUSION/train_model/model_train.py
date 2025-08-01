#!/usr/bin/env python
# coding: utf-8

import argparse
import datetime

# Import necessary libraries and modules
import os
import random
import sys
from collections import Counter, defaultdict
from itertools import product

import lightning as L
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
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

# Local imports
from ..data_utils import OmicsDNADataModule
from ..dl_utils import LitAutoEncoder, AutoEncoder, ceil_pow2


def main(args):
    global_rank = (
        os.environ.get("SLURM_PROCID")
        or os.environ.get("RANK")
        or os.environ.get("LOCAL_RANK")
        or 0
    )
    if global_rank == 0:
        print("Starting main function")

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
    data_module.setup("fit")

    if global_rank == 0:
        print("Initializing model")

    DNA_i_to_w = {
        i: word
        for i, word in enumerate(
            ["<PAD>", "ukn"] + ["".join(i) for i in product(*(args.token_len * ["ACTG"]))]
        )
    }

    if global_rank == 0 and not (args.try_run):
        wandb.init(
            name=f"{args.org}_{str(args.latent_dims)}",
            id=load("last_wandb.run.id.pkl") if args.to_continue else None,
            resume="allow",
            project=args.project_name,
            save_code=True,
            tags=[f"dims_{str(args.latent_dims)}", args.org],
            notes=str(args),
            config=vars(args),
        )
        dump(wandb.run.id, "last_wandb.run.id.pkl")

    wandb_logger = WandbLogger(
        project=args.project_name,
        save_code=True,
    )

    lr_monitor = LearningRateMonitor(logging_interval="step")

    checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints",
        every_n_train_steps=100,
        filename=args.model_name + "_{epoch}",
        verbose=True,
        save_last=True,
    )

    profiler = (
        AdvancedProfiler(dirpath="./tmp", filename="AdvancedProfiler_1.txt")
        if args.to_profile
        else None
    )

    accumulate_grad_batches = max(
        16 * 4 * 4 // (args.gpu_count * args.num_nodes * args.batch_size), 1
    )
    res_batch_size = args.gpu_count * args.num_nodes
    total_steps = args.max_epoch * len(data_module.train_dataloader()) // res_batch_size

    if args.checkpoint_load != "":
        autoencoder = LitAutoEncoder.load_from_checkpoint(
            args.checkpoint_load,
            total_steps=total_steps,
            lr=10**-3,
            args=args,
            model=AutoEncoder(
                args=args,
                vocab_size=len(DNA_i_to_w),
                input_dim=ceil_pow2(len(data_module.target_features)),
                embed_dim=args.emb_dims,
                latent_dim=args.latent_dims,
                num_layers=args.att_layer_num,
                omics_dropout=args.omics_dropout,
            ),
        )
    else:
        autoencoder = LitAutoEncoder(
            args=args,
            model=AutoEncoder(
                args=args,
                vocab_size=len(DNA_i_to_w),
                input_dim=ceil_pow2(len(data_module.target_features)),
                embed_dim=args.emb_dims,
                latent_dim=args.latent_dims,
                num_layers=args.att_layer_num,
                omics_dropout=args.omics_dropout,
            ),
            total_steps=total_steps,
            lr=10**-3,
        )

    if args.load_model != "":
        loaded_dict = torch.load(args.load_model)
        model_dict = autoencoder.model.state_dict()

        if "position_embedding.weight" in loaded_dict and "position_embedding.weight" in model_dict:
            pre_trained_weights = loaded_dict["position_embedding.weight"]
            current_weights = model_dict["position_embedding.weight"]
            current_weights[: pre_trained_weights.shape[0], :] = pre_trained_weights
            model_dict["position_embedding.weight"] = current_weights

        autoencoder.model.load_state_dict(model_dict)

    class CustomCallback(L.Callback):
        def __init__(self, step_frequency=1000):
            super().__init__()
            self.step_frequency = step_frequency

        def on_train_batch_end(self, trainer, pl_module):
            global_step = trainer.global_step
            if global_step % self.step_frequency == 0:
                print(f"Callback triggered at step {global_step}")
                current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                filename = f"model/{args.model_name}_model_weights_{current_time}.pth"
                torch.save(autoencoder.state_dict(), filename)
                print("MODEL SAVED")

    trainer = L.Trainer(
        default_root_dir="tmp",
        accumulate_grad_batches=accumulate_grad_batches,
        precision=args.precision,
        max_epochs=args.max_epoch,
        logger=None if args.try_run else wandb_logger,
        accelerator="gpu",
        devices=args.gpu_count,
        strategy="ddp",
        num_nodes=args.num_nodes,
        check_val_every_n_epoch=100,
        callbacks=[
            lr_monitor,
            checkpoint_callback,
            ModelSummary(max_depth=1),
        ],
        gradient_clip_val=0.25,
        log_every_n_steps=10,
    )

    if global_rank == 0:
        print("Start training")

    if args.max_epoch:
        trainer.fit(
            autoencoder, datamodule=data_module, ckpt_path="last" if args.to_continue else None
        )

    if global_rank == 0:
        print("DONE")
        current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"model/{args.model_name}_model_weights_{current_time}.pth"
        torch.save(autoencoder.state_dict(), filename)
        print("MODEL SAVED")

    trainer.test(
        autoencoder, datamodule=data_module, ckpt_path="last" if args.to_continue else None
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Training AE model")

    parser.add_argument("--try_run", help="Add not to log in wandb", action="store_true")
    parser.add_argument("--to_continue", action="store_true")
    parser.add_argument("--path", help="Path to the model", default="models/model_weights/AE.ckpt")
    parser.add_argument("--gpu_count", default=1, type=int)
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

    args = parser.parse_args()

    main(args)
