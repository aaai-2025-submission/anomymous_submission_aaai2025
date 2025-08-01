import datetime

import lightning as L
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning.pytorch.utilities import grad_norm
from torcheval.metrics.functional import (
    binary_accuracy,
    binary_auprc,
    binary_auroc,
    binary_f1_score,
    binary_precision,
    binary_recall,
)

from ..config import UKN_TOKEN
from .masking import mask_omics, mask_tokens
from .schedulers import CosineAnnealingWarmupRestarts
from .utils import binary_mcc

EPS = 1e-8

class LitAutoEncoder(L.LightningModule):
    """
    PyTorch Lightning wrapper for the AutoEncoder model.

    This class handles all aspects of training, validation, and testing for the autoencoder:
    - Loss computation with multiple components (omics reconstruction, token prediction)
    - Comprehensive metrics tracking (accuracy, precision, recall, F1, MCC, ROC-AUC, PR-AUC)
    - Learning rate scheduling with warmup and cosine annealing
    - data masking for self-supervised learning
    - Model checkpointing and logging

    Training strategy:
    - Masked reconstruction: Randomly masks portions of input data for denoising
    - Multi-objective optimization: Balances omics and token reconstruction losses
    - Weighted loss components based on configuration
    - Comprehensive evaluation metrics for both masked and non-masked regions

    Key features:
    - Automatic mixed precision support
    - Gradient norm monitoring
    - Wandb integration for experiment tracking
    - Model checkpointing at epoch end
    - Detailed metric logging for all data types

    Args:
        args: Configuration object with training hyperparameters
        model: The AutoEncoder model to train
        total_steps (int): Total number of training steps for scheduling
        lr (float): Initial learning rate
        to_mask (bool): Whether to apply masking during training
    """

    def __init__(self, args, model, total_steps, lr, to_mask=True):
        super().__init__()
        self.args = args
        self.lr = lr
        self.model = model
        self.total_steps = total_steps
        self.last_metrics_step = 0

        # Matrices for semantic embedding (future extension)
        self.tar_list = None
        self.comp_list = None
        self.to_mask = to_mask

    def on_before_optimizer_step(self, optimizer):
        # Compute the 2-norm for each layer
        # If using mixed precision, the gradients are already unscaled here
        norms = grad_norm(self.model, norm_type=2)
        self.log_dict(norms)

    def loss_function(
        self, recon_x, x_sp, omics_mask, recon_tokens, tokens, tokens_masked, avl_vec, sentence_x
    ):
        """
        Comprehensive loss function combining multiple objectives.

        Computes losses for:
        1. Omics reconstruction (both masked and non-masked regions)
        2. Token prediction (masked language modeling)
        3. Comprehensive evaluation metrics

        Returns:
            dict: Dictionary containing all computed losses and metrics
        """
        metrics = {}

        # Loss for omics reconstruction
        x = x_sp.to_dense()  # Convert sparse tensor to dense for loss computation
        mask = avl_vec & (~omics_mask)  # Available but masked regions
        masked_x = x[torch.where(mask)[0], :, torch.where(mask)[1]]
        masked_recon_x = recon_x[torch.where(mask)[0], :, torch.where(mask)[1]]

        non_mask = avl_vec & omics_mask  # Available and non-masked regions
        non_masked_x = x[torch.where(non_mask)[0], :, torch.where(non_mask)[1]]
        non_masked_recon_x = recon_x[torch.where(non_mask)[0], :, torch.where(non_mask)[1]]

        # Binary cross-entropy loss with positive class weighting
        pos_weight = torch.ones(masked_recon_x.shape).to(recon_x.device) * 10
        creterium_maksed = nn.BCEWithLogitsLoss(reduction="mean", pos_weight=pos_weight)

        pos_weight = torch.ones(non_masked_recon_x.shape).to(recon_x.device) * 10
        creterium_non_maksed = nn.BCEWithLogitsLoss(reduction="mean", pos_weight=pos_weight)

        # Weighted combination prioritizing masked region reconstruction
        recon_loss_features = (
            3 * creterium_maksed(masked_recon_x, masked_x) + 
            creterium_non_maksed(non_masked_recon_x, non_masked_x)
        )

        metrics["recon_loss_features"] = recon_loss_features

        # Loss for token prediction (masked language modeling)
        recon_tokens = recon_tokens.view(-1, recon_tokens.size(-1))
        token_mask = tokens_masked.flatten() == UKN_TOKEN
        tokens = tokens.flatten()
        if self.to_mask:
            # Only compute loss on masked tokens
            recon_loss_tokens = F.cross_entropy(
                recon_tokens[token_mask], tokens[token_mask], reduction="mean", ignore_index=0
            )
        else:
            # Compute loss on all tokens
            recon_loss_tokens = F.cross_entropy(
                recon_tokens, tokens, reduction="mean", ignore_index=0
            )
        metrics["recon_loss_tokens"] = recon_loss_tokens

        # Combined weighted loss
        metrics["sum_loss"] = (
            float(self.args.omics_weight) * recon_loss_features
            + float(self.args.tokens_weight) * recon_loss_tokens
        )

        # Comprehensive evaluation metrics (computed periodically to save computation)
        if self.global_step - self.last_metrics_step >= 1:
            self.last_metrics_step = self.global_step
            with torch.no_grad():
                # Omics metrics for non-masked regions
                omics_pred, omics_true = (non_masked_recon_x > 0.1).flatten().long(), (
                    non_masked_x > 0.1
                ).flatten().long()
                metrics["non_masked_omics_accuracy"] = binary_accuracy(
                    omics_pred,
                    omics_true,
                )
                metrics["non_masked_omics_recall"] = binary_recall(
                    omics_pred,
                    omics_true,
                )
                metrics["non_masked_omics_precision"] = binary_precision(
                    omics_pred,
                    omics_true,
                )
                metrics["non_masked_omics_f1"] = binary_f1_score(
                    omics_pred,
                    omics_true,
                )
                metrics["non_masked_omics_mcc"] = binary_mcc(
                    omics_pred,
                    omics_true,
                )
                try:
                    metrics["non_masked_omics_rocauc"] = binary_auroc(
                        non_masked_recon_x.flatten(),
                        omics_true,
                    )
                    metrics["non_masked_omics_auprc"] = binary_auprc(
                        non_masked_recon_x.flatten(),
                        omics_true,
                    )
                except:
                    metrics["non_masked_omics_rocauc"] = 0.5
                    metrics["non_masked_omics_auprc"] = 0.0

                # Omics metrics for masked regions
                omics_pred, omics_true = (masked_recon_x > 0.1).flatten().long(), (
                    masked_x > 0.1
                ).flatten().long()
                metrics["masked_omics_accuracy"] = binary_accuracy(
                    omics_pred,
                    omics_true,
                )
                metrics["masked_omics_recall"] = binary_recall(
                    omics_pred,
                    omics_true,
                )
                metrics["masked_omics_precision"] = binary_precision(
                    omics_pred,
                    omics_true,
                )
                metrics["masked_omics_f1"] = binary_f1_score(
                    omics_pred,
                    omics_true,
                )
                metrics["masked_omics_mcc"] = binary_mcc(
                    omics_pred,
                    omics_true,
                )

                try:
                    metrics["masked_omics_rocauc"] = binary_auroc(
                        masked_recon_x.flatten(),
                        omics_true,
                    )
                    metrics["masked_omics_auprc"] = binary_auprc(
                        masked_recon_x.flatten(),
                        omics_true,
                    )
                except:
                    metrics["masked_omics_rocauc"] = 0.5
                    metrics["masked_omics_auprc"] = 0.0

                # Token prediction metrics
                metrics["emb_accuracy"] = torch.mean(
                    (torch.argmax(recon_tokens, 1) == tokens) * 1.0
                )
                metrics["emb_masked_accuracy"] = torch.mean(
                    (torch.argmax(recon_tokens, 1) == tokens)[token_mask] * 1.0
                )

                # Log example predictions for debugging
                self.logger.log_table(
                    key="Token Table",
                    columns=["Target", "Masked", "Prediction"],
                    data=np.hstack(
                        [
                            tokens.flatten()[50:100, None].detach().cpu().numpy(),
                            tokens_masked.flatten()[50:100, None].detach().cpu().numpy(),
                            torch.argmax(recon_tokens, 1)[50:100, None].detach().cpu().numpy(),
                        ]
                    ),
                )

        return metrics

    def training_step(self, batch, batch_idx):
        """Training step with data masking and loss computation."""
        DNA_tokens, DNA_ids, X_batch, avl_vec, interval = batch

        # Apply masking for self-supervised learning
        X_batch_masked, omics_mask = mask_omics(X_batch, p=0.1 if self.to_mask else 0.0)
        DNA_ids_masked = mask_tokens(DNA_ids, p=0.15 if self.to_mask else 0.0)

        # Forward pass
        recon_x, recon_emb, latent_x, sentence_x = self.model(X_batch_masked, DNA_ids_masked)

        # Compute losses and metrics
        metrics = self.loss_function(
            recon_x, X_batch, omics_mask, recon_emb, DNA_ids, DNA_ids_masked, avl_vec, sentence_x
        )

        # Log all metrics
        for key in metrics:
            self.log(f"{key}/train", metrics[key], on_step=True, on_epoch=False, logger=True)
        return metrics["sum_loss"]

    def validation_step(self, batch, batch_idx):
        """Validation step with same processing as training."""
        DNA_tokens, DNA_ids, X_batch, avl_vec, interval = batch
        X_batch_masked, omics_mask = mask_omics(X_batch, p=0.1 if self.to_mask else 0.0)
        DNA_ids_masked = mask_tokens(DNA_ids, p=0.15 if self.to_mask else 0.0)
        recon_x, recon_emb, latent_x, sentence_x = self.model(X_batch_masked, DNA_ids_masked)
        metrics = self.loss_function(
            recon_x, X_batch, omics_mask, recon_emb, DNA_ids, DNA_ids_masked, avl_vec, sentence_x
        )
        for key in metrics:
            self.log(f"{key}/val", metrics[key], on_step=True, on_epoch=False, logger=True)
        return metrics["sum_loss"]

    def test_step(self, batch, batch_idx):
        """Test step for final model evaluation."""
        DNA_tokens, DNA_ids, X_batch, avl_vec, interval = batch
        X_batch_masked, omics_mask = mask_omics(X_batch, p=0.1 if self.to_mask else 0.0)
        DNA_ids_masked = mask_tokens(DNA_ids, p=0.15 if self.to_mask else 0.0)
        recon_x, recon_emb, latent_x, sentence_x = self.model(X_batch_masked, DNA_ids_masked)
        metrics = self.loss_function(
            recon_x, X_batch, omics_mask, recon_emb, DNA_ids, DNA_ids_masked, avl_vec, sentence_x
        )
        for key in metrics:
            self.log(f"{key}/test", metrics[key], on_step=False, on_epoch=True, logger=True)

        return metrics["sum_loss"]

    def predict_step(self, batch, batch_idx):
        """Prediction step for inference without masking."""
        DNA_tokens, DNA_ids, X_batch, avl_vec, interval = batch
        recon_x, recon_emb, latent_x, sentence_x = self.model(X_batch, DNA_ids)
        return recon_x, recon_emb, latent_x, sentence_x, interval

    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler."""
        optimizer = torch.optim.AdamW(self.parameters(), lr=float(self.lr), weight_decay=10**-5)
        scheduler = CosineAnnealingWarmupRestarts(
            optimizer,
            warmup_steps=self.total_steps // 10,
            first_cycle_steps=self.total_steps,
            min_lr=0.000001,
            gamma=0.5,
            max_lr=0.0001,
        )

        return [optimizer], [scheduler]

    def on_train_batch_end(self, outputs, batch, batch_idx):
        """Update learning rate scheduler after each batch."""
        scheduler = self.lr_schedulers()
        scheduler.step()

    def on_train_epoch_end(self) -> None:
        """Save model checkpoint at the end of each epoch."""
        if self.global_rank == 0:
            current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            filename = f"models/model_weights/{current_time}.pth"
            torch.save(self.model.state_dict(), filename)
            print("MODEL SAVED")


class LitEncoder(L.LightningModule):
    """
    PyTorch Lightning wrapper for encoder-only models.

    This class is similar to LitAutoEncoder but focuses only on encoding functionality
    without reconstruction. Useful for tasks like:
    - Feature extraction
    - Representation learning
    - Downstream classification tasks
    - Latent space analysis

    The forward function and loss_function are left empty for custom implementation
    based on specific use cases and requirements.

    Key features:
    - Same training infrastructure as LitAutoEncoder
    - Automatic mixed precision support
    - Gradient norm monitoring
    - Wandb integration for experiment tracking
    - Model checkpointing at epoch end
    - Configurable masking for self-supervised learning

    Args:
        args: Configuration object with training hyperparameters
        model: The encoder model to train (should have only encoder components)
        total_steps (int): Total number of training steps for scheduling
        lr (float): Initial learning rate
        to_mask (bool): Whether to apply masking during training
    """

    def __init__(self, args, model, total_steps, lr, to_mask=True):
        super().__init__()
        self.args = args
        self.lr = lr
        self.model = model
        self.total_steps = total_steps
        self.last_metrics_step = 0

        # Matrices for semantic embedding (future extension)
        self.tar_list = None
        self.comp_list = None
        self.to_mask = to_mask
        self.tau = 1.0

    def on_before_optimizer_step(self, optimizer):
        # Compute the 2-norm for each layer
        # If using mixed precision, the gradients are already unscaled here
        norms = grad_norm(self.model, norm_type=2)
        self.log_dict(norms)

    def get_probabilities(self, pairwice_exp_prod, target_exp_prod):
        """
        Get the probabilities for the left and right vectors.
        Args:
            exp_pairwice_prod: [batch_size, batch_size]
            exp_left_prod: [batch_size]
        Returns:
            probs: [batch_size, batch_size]
        """
        probs = pairwice_exp_prod.detach().clone()
        probs.diagonal().copy_(target_exp_prod)
        probs = probs / probs.sum(dim=1, keepdim=True)
        return probs

    def get_no_grad_metrics(self, pairwice_exp_prod, target_exp_prod, interval_types):
        """
        Get the metrics for the left and right vectors.
        Args:
            pairwice_exp_prod: [batch_size, batch_size]
            target_exp_prod: [batch_size]
        """
        metrics = {}
        with torch.no_grad():
            parallel_idx = torch.where(interval_types == 4)[0]
            antiparallel_idx = parallel_idx - 1
            probs = self.get_probabilities(pairwice_exp_prod, target_exp_prod)
            probs[antiparallel_idx, parallel_idx] = 0.0
            probs[parallel_idx, antiparallel_idx] = 0.0
            for k in [1, 5]:
                if k > probs.shape[1]:
                    continue
                topk_probs, topk_indices = torch.topk(probs, dim=1, k=k)
                for type in [1, 2, 3, 4]:
                    metrics[f"recall_{k}/type_{type}"] = (
                        (topk_indices == torch.arange(pairwice_exp_prod.shape[0]).unsqueeze(1).to(topk_indices.device))
                        .any(dim=1)[interval_types == type]
                        .float()
                        .mean()
                    )
                metrics[f"recall_{k}/total"] = (
                    (topk_indices == torch.arange(pairwice_exp_prod.shape[0]).unsqueeze(1).to(topk_indices.device))
                    .any(dim=1)
                    .float()
                    .mean()
                )
        return metrics

    def get_no_grad_metrics_antiparallel(self, pairwice_exp_prod, parallel_idx, antiparallel_idx):
        """
        Get the metrics for the left and right vectors.
        Args:
            pairwice_exp_prod: [batch_size, batch_size]
            parallel_idx: [batch_size]
            antiparallel_idx: [batch_size]
        """
        metrics = {}
        with torch.no_grad():
            loc_exps = pairwice_exp_prod.detach().clone()  # [batch_size, batch_size]\
            loc_exps.diagonal().fill_(0.0)  # [batch_size, batch_size]
            loc_probs = loc_exps / loc_exps.sum(dim=1, keepdim=True)  # [batch_size, batch_size]
            parallel_probs = loc_probs[parallel_idx]  # [T4, batch_size]
            antiparallel_probs = loc_probs[antiparallel_idx]  # [T4, batch_size
            probs = torch.cat([parallel_probs, antiparallel_probs], dim=0)  # [2T4, batch_size]
            tar_idx = torch.cat([antiparallel_idx, parallel_idx], dim=0)  # [2T4]
            for k in [1, 5]:
                if k > probs.shape[1]:
                    continue
                topk_probs, topk_indices = torch.topk(probs, dim=1, k=k)  # [2T4, k], [2T4, k]
                metrics[f"recall_{k}/type_antiparallel"] = (
                    (topk_indices == tar_idx.unsqueeze(1)).any(dim=1).float().mean()
                )

        return metrics

    def loss_function(
        self,
        avg_embeddings: torch.Tensor,  # [batch_size, 2, embed_dim]
        interval_types: torch.Tensor,  # [batch_size]
    ):
        """
        Computes four contrastive-style losses and their means.
        """
        metrics = {}
        batch_size, _, embed_dim = avg_embeddings.shape
        device = avg_embeddings.device
        tau_inv = 1.0 / self.tau  # invert once to save divisions

        if torch.isnan(avg_embeddings).any():
            print(f"NaN avg_embeddings: {avg_embeddings}")
            raise ValueError("NaN avg_embeddings detected")

        left_vecs, right_vecs = avg_embeddings.unbind(dim=1)  # [batch_size, embed_dim] each

        exp_matrix = torch.exp(left_vecs @ right_vecs.T * tau_inv) # [batch_size, batch_size]

        if torch.isnan(exp_matrix).any():
            print(f"NaN exp_left: {exp_matrix}")
            raise ValueError("NaN exp_left or exp_right detected")

        direct_vector = exp_matrix.diag()
        sum_exp_matrix = exp_matrix.sum(dim=1)

        direct_loss = -(
            torch.log(direct_vector + EPS) - 
            torch.log(sum_exp_matrix + EPS)
        ) # [batch_size]

        with torch.no_grad():
            direct_prob_matrix = exp_matrix / (sum_exp_matrix + EPS)[:, None] # [batch_size, batch_size]
            direct_argsort_matrix = torch.argsort(direct_prob_matrix, dim=1, descending=True) # [batch_size, batch_size]

            for k in [1, 5]:
                if k > direct_argsort_matrix.shape[1]:
                    continue
                direct_topk_indices = direct_argsort_matrix[:, :k] # [batch_size, k]

                for type in [1, 2, 3, 4]:
                    metrics[f"recall_{k}/type_{type}"] = (
                        (direct_topk_indices == torch.arange(batch_size).unsqueeze(1).to(direct_topk_indices.device))
                        .any(dim=1)[interval_types[:, 0] == type]
                        .float()
                        .mean()
                    )
            metrics.update({
                "probabilities/direct/train": direct_prob_matrix.diagonal().mean(),
            })

            # Return 0 if no samples of a type exist
            type1_mask = interval_types[:, 0] == 1
            type2_mask = interval_types[:, 0] == 2
            type3_mask = interval_types[:, 0] == 3
            type4_mask = interval_types[:, 0] == 4

            metrics["loss/type_1"] = (
                direct_loss[type1_mask].mean()
                if type1_mask.any()
                else torch.tensor(0.0, device=direct_loss.device)
            )
            metrics["loss/type_2"] = (
                direct_loss[type2_mask].mean()
                if type2_mask.any()
                else torch.tensor(0.0, device=direct_loss.device)
            )
            metrics["loss/type_3"] = (
                direct_loss[type3_mask].mean()
                if type3_mask.any()
                else torch.tensor(0.0, device=direct_loss.device)
            )
            metrics["loss/type_4"] = (
                direct_loss[type4_mask].mean()
                if type4_mask.any()
                else torch.tensor(0.0, device=direct_loss.device)
            )

        if torch.isnan(direct_loss).any():
            print(f"NaN direct_loss: {direct_loss}")
            raise ValueError("NaN direct_loss detected")

        metrics["loss/direct"] = (
            direct_loss.mean()
            if direct_loss.any()
            else torch.tensor(0.0, device=direct_loss.device)
        )

        metrics.update(
            {
                "loss/total": 
                metrics["loss/direct"]
            }
        )
        return metrics

    def forward(self, x_sp_masked, tokens_masked, intervals):
        """
        Forward function for encoder-only model.

        This function processes the inputs through the encoder-only model
        and returns the latent embeddings for downstream tasks.

        Args:
            x_sp_masked: Masked sparse omics data
            tokens_masked: Masked sequence tokens
            intervals: Intervals

        Returns:
            latent_embeddings: Normalized joint latent representation from the encoder
        """
        return self.model(x_sp_masked, tokens_masked, intervals)

    def extract_mean_embeddings(self, embeddings, interval, sub_interval):
        """
        Extract the mean embeddings for the sub-intervals.
        Args:
            embeddings: [L, embed_dim] pytorch tensor
            interval: [2] numpy array
            sub_interval: [2] numpy array
        Returns:
            avg_embeddings: [embed_dim] pytorch tensor
        """
        # For type 4 intervals (antiparallel), we want to use the same genomic coordinates
        # regardless of strand, since the DNA sequence is already reverse-complemented
        # in the data loading process
        if interval[2] == "+":
            biased_idx = [int(sub_interval[0] - interval[0]), int(sub_interval[1] - interval[0])]
        elif interval[2] == "-":
            biased_idx = [int(interval[1] - sub_interval[1]), int(interval[1] - sub_interval[0])]
        else:
            raise ValueError("Invalid strand")
            
        avg_embeddings = embeddings[int(biased_idx[0]) : int(biased_idx[1])].mean(dim=0)
        if torch.isnan(avg_embeddings).any():
            print(f"embeddings: {embeddings}")
            print(f"Interval: {interval}")
            print(f"Sub_interval: {sub_interval}")
            print(f"Biased_idx: {biased_idx}")
            print(f"Avg_embeddings: {avg_embeddings}")
            raise ValueError("NaN avg_embeddings detected")
        return avg_embeddings

    def summarize_embeddings(
        self, embeddings, interval, pad_interval
    ):
        """
        Summarize the embeddings by provided batch using Python loops
        Args:
            embeddings: [batch_size, L, embed_dim] pytorch tensor
            interval: [batch_size, 5] numpy array
            pad_interval: [batch_size, 5] numpy array
        Returns:
            avg_embeddings: [batch_size, embed_dim]
        """
        batch_size, seq_len, embed_dim = embeddings.shape
        device = embeddings.device

        # Initialize output tensor
        avg_embeddings = torch.zeros(batch_size, embed_dim, device=device)

        # Process each sample in the batch using Python loops
        for i in range(batch_size):
            # Extract intervals for this sample (columns 1:3 contain start and end positions)
            pad_interval_i = np.array([int(pad_interval[i, 1]), int(pad_interval[i, 2]), pad_interval[i, 3]], 
                                  dtype=object)
            interval_i = np.array([int(interval[i, 1]), int(interval[i, 2]), interval[i, 3]], 
                                           dtype=object)

            # Extract mean embeddings for left and right sub-intervals
            avg_embeddings[i] = self.extract_mean_embeddings(
                embeddings[i], pad_interval_i, interval_i
            )
            if torch.isnan(avg_embeddings[i]).any():
                print(f"NaN avg_embeddings: {avg_embeddings[i]}")
                print(f"Interval: {interval_i}")
                print(f"Pad_interval: {pad_interval_i}")
                raise ValueError("NaN avg_embeddings detected")

        return avg_embeddings

    def training_step(self, batch, batch_idx):
        """
        Training step for encoder-only model.
        Args:
            batch: Tuple of
                left_DNA_tokens, right_DNA_tokens: [batch_size, L] numpy array
                left_DNA_ids, right_DNA_ids: [batch_size, L] numpy array
                left_feature_matr, right_feature_matr: [batch_size, L, N_channels] numpy array
                left_is_feature_available, right_is_feature_available: [batch_size, L] numpy array
                left_interval, right_interval: [batch_size, 5] numpy array
                left_pad_interval, right_pad_interval: [batch_size, 5] numpy array
                interval_types: [batch_size,] numpy array
            batch_idx: Batch index
        Returns:
            loss_total: Total loss for the batch
        """
        try:
            (
                left_DNA_tokens, right_DNA_tokens,
                left_DNA_ids, right_DNA_ids,
                left_feature_matr, right_feature_matr,
                left_is_feature_available, right_is_feature_available,
                left_interval, right_interval,
                left_pad_interval, right_pad_interval,
                interval_types
            ) = batch

            # Apply masking
            left_feature_matr_masked, left_omics_mask = mask_omics(
                left_feature_matr   , p=0.1 if self.to_mask else 0.0
            )  # [batch_size, L, N_channels]
            right_feature_matr_masked, right_omics_mask = mask_omics(
                right_feature_matr, p=0.1 if self.to_mask else 0.0
            )  # [batch_size, L, N_channels]
            left_DNA_ids_masked = mask_tokens(left_DNA_ids, p=0.15 if self.to_mask else 0.0)  # [batch_size, L]
            right_DNA_ids_masked = mask_tokens(right_DNA_ids, p=0.15 if self.to_mask else 0.0)  # [batch_size, L]

            # Forward pass - customize based on your implementation
            left_embeddings = self.forward(
                left_feature_matr_masked, left_DNA_ids_masked, left_interval
            )  # [batch_size, L, embed_dim]
            right_embeddings = self.forward(
                right_feature_matr_masked, right_DNA_ids_masked, right_interval
            )  # [batch_size, L, embed_dim]
            # Normalize the embeddings
            left_embeddings = torch.nn.functional.normalize(left_embeddings, dim=2)  # [batch_size, L, embed_dim]
            right_embeddings = torch.nn.functional.normalize(right_embeddings, dim=2)  # [batch_size, L, embed_dim]
            if self.global_rank == 0:
                if left_embeddings.isnan().any() or right_embeddings.isnan().any():
                    print(f"NaN left_embeddings: {left_embeddings}")
                    print(f"NaN right_embeddings: {right_embeddings}")
                    raise ValueError("NaN left_embeddings or right_embeddings detected")
            # Summarize the embeddings by provided batch
            left_avg_embeddings = self.summarize_embeddings(
                left_embeddings, left_interval, left_pad_interval
            )  # [batch_size, embed_dim]
            right_avg_embeddings = self.summarize_embeddings(
                right_embeddings, right_interval, right_pad_interval
            )  # [batch_size, embed_dim]

            avg_embeddings = torch.stack([left_avg_embeddings, right_avg_embeddings], dim=1)  # [batch_size, 2, embed_dim]

            # Compute losses and metrics - customize based on your implementation
            metrics = self.loss_function(avg_embeddings, interval_types)

            # Log all metrics
            if metrics:
                for key in metrics:
                    self.log(f"{key}/train", metrics[key], on_step=True, on_epoch=False, logger=True)
                return metrics.get("loss/total", 0)

        except ValueError as e:
            if "NaN" in str(e):
                print(f"Skipping batch {batch_idx} in training due to NaN values.")
                return None
            raise e

    def validation_step(self, batch, batch_idx):
        """
        Validation step for encoder-only model.
        Args:
            batch: Batch data for validation
            batch_idx: Batch index
        Returns:
            loss_total: Total loss for the batch
        """
        try:
            (
                left_DNA_tokens, right_DNA_tokens,
                left_DNA_ids, right_DNA_ids,
                left_feature_matr, right_feature_matr,
                left_is_feature_available, right_is_feature_available,
                left_interval, right_interval,
                left_pad_interval, right_pad_interval,
                interval_types
            ) = batch

            # Forward pass - customize based on your implementation
            left_embeddings = self.forward(
                left_feature_matr, left_DNA_ids, left_interval
            )  # [batch_size, L, embed_dim]
            right_embeddings = self.forward(
                right_feature_matr, right_DNA_ids, right_interval
            )  # [batch_size, L, embed_dim]

            # Normalize the embeddings
            left_embeddings = torch.nn.functional.normalize(left_embeddings, dim=2)  # [batch_size, L, embed_dim]
            right_embeddings = torch.nn.functional.normalize(right_embeddings, dim=2)  # [batch_size, L, embed_dim]
            if self.global_rank == 0:
                if left_embeddings.isnan().any() or right_embeddings.isnan().any():
                    print(f"NaN left_embeddings: {left_embeddings}")
                    print(f"NaN right_embeddings: {right_embeddings}")
                    raise ValueError("NaN left_embeddings or right_embeddings detected")
            # Summarize the embeddings by provided batch
            left_avg_embeddings = self.summarize_embeddings(
                left_embeddings, left_interval, left_pad_interval
            )  # [batch_size, embed_dim]
            right_avg_embeddings = self.summarize_embeddings(
                right_embeddings, right_interval, right_pad_interval
            )  # [batch_size, embed_dim]

            avg_embeddings = torch.stack([left_avg_embeddings, right_avg_embeddings], dim=1)  # [batch_size, 2, embed_dim]

            # Compute losses and metrics - customize based on your implementation
            metrics = self.loss_function(avg_embeddings, interval_types)

            # Log all metrics
            if metrics:
                for key in metrics:
                    self.log(f"{key}/val", metrics[key], on_step=True, on_epoch=False, logger=True)
                return metrics.get("loss/total", 0)

        except ValueError as e:
            if "NaN" in str(e):
                print(f"Skipping batch {batch_idx} in validation due to NaN values.")
                return None
            raise e

    def test_step(self, batch, batch_idx):
        """
        Test step for encoder-only model.
        Args:
            batch: Batch data for testing
            batch_idx: Batch index
        Returns:
            loss_total: Total loss for the batch
        """
        try:
            (
                left_DNA_tokens, right_DNA_tokens,
                left_DNA_ids, right_DNA_ids,
                left_feature_matr, right_feature_matr,
                left_is_feature_available, right_is_feature_available,
                left_interval, right_interval,
                left_pad_interval, right_pad_interval,
                interval_types
            ) = batch

            # Forward pass - customize based on your implementation
            left_embeddings = self.forward(
                left_feature_matr, left_DNA_ids, left_interval
            )  # [batch_size, L, embed_dim]
            right_embeddings = self.forward(
                right_feature_matr, right_DNA_ids, right_interval
            )  # [batch_size, L, embed_dim]

            # Normalize the embeddings
            left_embeddings = torch.nn.functional.normalize(left_embeddings, dim=2)  # [batch_size, L, embed_dim]
            right_embeddings = torch.nn.functional.normalize(right_embeddings, dim=2)  # [batch_size, L, embed_dim]
            if self.global_rank == 0:
                if left_embeddings.isnan().any() or right_embeddings.isnan().any():
                    print(f"NaN left_embeddings: {left_embeddings}")
                    print(f"NaN right_embeddings: {right_embeddings}")
                    raise ValueError("NaN left_embeddings or right_embeddings detected")
            # Summarize the embeddings by provided batch
            left_avg_embeddings = self.summarize_embeddings(
                left_embeddings, left_interval, left_pad_interval
            )  # [batch_size, embed_dim]
            right_avg_embeddings = self.summarize_embeddings(
                right_embeddings, right_interval, right_pad_interval
            )  # [batch_size, embed_dim]

            avg_embeddings = torch.stack([left_avg_embeddings, right_avg_embeddings], dim=1)  # [batch_size, 2, embed_dim]

            # Compute losses and metrics - customize based on your implementation
            metrics = self.loss_function(avg_embeddings, interval_types)

            # Log all metrics
            if metrics:
                for key in metrics:
                    self.log(f"{key}/test", metrics[key], on_step=False, on_epoch=True, logger=True)
                return metrics.get("loss/total", 0)

            return metrics["loss/total"]
        except ValueError as e:
            if "NaN" in str(e):
                print(f"Skipping batch {batch_idx} in test due to NaN values.")
                return None
            raise e
    
    def predict_step(self, batch, batch_idx):
        """
        Test step for encoder-only model.
        Args:
            batch: Batch data for testing
            batch_idx: Batch index
        Returns:
            loss_total: Total loss for the batch
        """
        try:
            (
                left_DNA_tokens, right_DNA_tokens,
                left_DNA_ids, right_DNA_ids,
                left_feature_matr, right_feature_matr,
                left_is_feature_available, right_is_feature_available,
                left_interval, right_interval,
                left_pad_interval, right_pad_interval,
                interval_types
            ) = batch

            # Forward pass - customize based on your implementation
            left_embeddings = self.forward(
                left_feature_matr, left_DNA_ids, left_interval
            )  # [batch_size, L, embed_dim]
            right_embeddings = self.forward(
                right_feature_matr, right_DNA_ids, right_interval
            )  # [batch_size, L, embed_dim]

            # Normalize the embeddings
            left_embeddings = torch.nn.functional.normalize(left_embeddings, dim=2)  # [batch_size, L, embed_dim]
            right_embeddings = torch.nn.functional.normalize(right_embeddings, dim=2)  # [batch_size, L, embed_dim]
            if self.global_rank == 0:
                if left_embeddings.isnan().any() or right_embeddings.isnan().any():
                    print(f"NaN left_embeddings: {left_embeddings}")
                    print(f"NaN right_embeddings: {right_embeddings}")
                    raise ValueError("NaN left_embeddings or right_embeddings detected")
            # Summarize the embeddings by provided batch
            left_avg_embeddings = self.summarize_embeddings(
                left_embeddings, left_interval, left_pad_interval
            )  # [batch_size, embed_dim]
            right_avg_embeddings = self.summarize_embeddings(
                right_embeddings, right_interval, right_pad_interval
            )  # [batch_size, embed_dim]

            avg_embeddings = torch.stack([left_avg_embeddings, right_avg_embeddings], dim=1)  # [batch_size, 2, embed_dim]

            return avg_embeddings, left_interval, right_interval
        except ValueError as e:
            if "NaN" in str(e):
                print(f"Skipping batch {batch_idx} in test due to NaN values.")
                return None
            raise e
            
        

    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler."""
        optimizer = torch.optim.AdamW(self.parameters(), lr=float(self.lr), weight_decay=10**-5)
        scheduler = CosineAnnealingWarmupRestarts(
            optimizer,
            warmup_steps=self.total_steps // 10,
            first_cycle_steps=self.total_steps,
            min_lr=0.000001,
            gamma=0.5,
            max_lr=0.0001,
        )

        return [optimizer], [scheduler]

    def on_train_batch_end(self, outputs, batch, batch_idx):
        """Update learning rate scheduler after each batch."""
        scheduler = self.lr_schedulers()
        scheduler.step()

    def on_train_epoch_end(self) -> None:
        """Save model checkpoint at the end of each epoch."""
        if self.global_rank == 0:
            current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            filename = f"models/model_weights/encoder_weights_{current_time}.pth"
            torch.save(self.model.state_dict(), filename)
            print("ENCODER MODEL SAVED")
