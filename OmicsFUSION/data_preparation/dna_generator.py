#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import random
import sys
from collections import Counter, defaultdict
from itertools import product

import lightning as L
import numpy as np
import pandas as pd
import pybedtools
import pyranges as pr
import torch
import torch.nn as nn
import torch.nn.functional as F
from Bio import SeqIO
from joblib import Parallel, delayed, load
from lightning.pytorch.loggers import WandbLogger
from scipy.sparse import coo_matrix, hstack, vstack
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelBinarizer
from torch.optim.lr_scheduler import StepLR
from torch.optim.sgd import SGD
from torch.utils import data
from torcheval.metrics import BinaryAUROC
from torcheval.metrics.functional import (
    binary_accuracy,
    binary_f1_score,
    binary_precision,
    binary_recall,
)
from tqdm import tqdm, trange


def main(target_chrm, org):
    DNA = load(f"../data/{org}/SupportFiles/{org}_DNA_seq.pkl")
    intervals = [
        i for i in load(f"../data/{org}/SupportFiles/all_intervals.pkl") if i[0] == target_chrm
    ]

    for interval in tqdm(intervals):
        chrom = interval[0]
        begin = int(interval[1])
        end = int(interval[2])
        with open(f"../data/{org}/Subtables/dna_{chrom}_{begin}_{end}.txt", "w") as file:
            file.write(DNA[chrom][begin:end].upper())


if __name__ == "__main__":
    target_chrm = sys.argv[1]
    org = sys.argv[2]
    main(target_chrm, org)
