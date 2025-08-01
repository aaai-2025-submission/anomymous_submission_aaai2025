import lightning as L
import numpy as np
import pandas as pd
import torch
from joblib import load
from torch.utils import data

from .base_dataset import Dataset


class OmicsDNADataModule(L.LightningDataModule):
    def __init__(
        self,
        org: str,
        att_seq_len=8192,
        table_seq_len=65536,
        only_one_tissue=False,
        run_attempt=False,
        loader_njobs=-1,
        batch_size=4,
        token_len=6,
        sub_seq=None,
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
        self.sub_seq = sub_seq

    def collate_fn(self, batch):
        """
        Custom collate function to be used with DataLoader.

        Parameters:
        - batch: list of samples fetched in each batch

        Returns:
        - batched_data: A tuple containing batched data (e.g., (batched_inputs, batched_labels))
        """
        # with open("output.txt", "w") as file:
        #     file.write(f"Batch content: {batch[0]}, {batch[1]}")
        DNA_tokens, DNA_ids, feature_matr, is_feature_available, intervals = zip(*batch)

        # Stack inputs and labels
        # DNA_tokens = torch.stack(DNA_tokens)
        DNA_ids = torch.stack(DNA_ids)
        feature_matr = torch.stack(feature_matr).coalesce()
        is_feature_available = torch.stack(is_feature_available)
        intervals = np.stack(intervals)

        return DNA_tokens, DNA_ids, feature_matr, is_feature_available, intervals

    def prepare_data(self):
        self.target_features = load(f"data/{self.org}/SupportFiles/target_features.pkl")
        if self.sub_seq is None:
            self.all_intervals = pd.read_pickle(
                f"data/{self.org}/SupportFiles/full_intervals_{self.att_seq_len}.pkl"
            ).values
        else:
            self.all_intervals = self.sub_seq

        if self.only_one_tissue and int(self.att_seq_len) == 512:
            self.train_intervals = pd.read_pickle(
                f"data/{self.org}/SupportFiles/train_intervals_{self.att_seq_len}_ALL.pkl"
            ).values
            self.test_intervals = pd.read_pickle(
                f"data/{self.org}/SupportFiles/test_intervals_{self.att_seq_len}_ALL.pkl"
            ).values
        else:
            if self.run_attempt:
                self.train_intervals = pd.read_pickle(
                    f"data/{self.org}/SupportFiles/train_intervals_subset.pkl"
                ).values
                self.test_intervals = pd.read_pickle(
                    f"data/{self.org}/SupportFiles/test_intervals_subset.pkl"
                ).values
            else:
                # Main part
                self.train_intervals = pd.read_pickle(
                    f"data/{self.org}/SupportFiles/train_intervals_{self.att_seq_len}.pkl"
                ).values
                self.test_intervals = pd.read_pickle(
                    f"data/{self.org}/SupportFiles/test_intervals_{self.att_seq_len}.pkl"
                ).values

            if self.only_one_tissue:
                self.train_intervals = self.train_intervals[self.train_intervals[:, 4] == "ALL"]
                self.test_intervals = self.test_intervals[self.test_intervals[:, 4] == "ALL"]

    def setup(self, stage: str):
        if stage == "fit":
            self.train_dataset = Dataset(
                self.org,
                self.target_features,
                self.train_intervals,
                self.token_len,
                self.table_seq_len,
            )

        if stage == "test":
            self.test_dataset = Dataset(
                self.org,
                self.target_features,
                self.test_intervals,
                self.token_len,
                self.table_seq_len,
            )

        if stage == "predict":
            self.test_intervals = self.all_intervals
            self.test_dataset = Dataset(
                self.org,
                self.target_features,
                self.test_intervals,
                self.token_len,
                self.table_seq_len,
            )
            self.all_dataset = Dataset(
                self.org,
                self.target_features,
                self.all_intervals,
                self.token_len,
                self.table_seq_len,
            )

    def train_dataloader(self):
        return data.DataLoader(
            self.train_dataset,
            shuffle=True,
            batch_size=int(self.batch_size),
            num_workers=int(self.loader_njobs),
            collate_fn=self.collate_fn,
        )

    def val_dataloader(self):
        self.val_dataset = Dataset(
            self.org,
            self.target_features,
            self.test_intervals[
                np.random.choice(self.test_intervals.shape[0], 1000, replace=False)
            ],
            self.token_len,
            self.table_seq_len,
        )
        return data.DataLoader(
            self.val_dataset,
            shuffle=False,
            batch_size=int(self.batch_size),
            num_workers=int(self.loader_njobs),
            collate_fn=self.collate_fn,
        )

    def test_dataloader(self):
        return data.DataLoader(
            self.test_dataset,
            shuffle=False,
            batch_size=int(self.batch_size) * 8,
            num_workers=int(self.loader_njobs),
            collate_fn=self.collate_fn,
        )

    def predict_dataloader(self):
        return data.DataLoader(
            self.all_dataset,
            shuffle=False,
            batch_size=int(self.batch_size) * 8,
            num_workers=int(self.loader_njobs),
            collate_fn=self.collate_fn,
        )
