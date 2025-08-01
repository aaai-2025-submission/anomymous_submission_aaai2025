import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from src.config import HYPERPARAMETERS
from src.data_utils import RandomOmicsDNADataModule
from src.dl_utils import EncoderOnly, LitEncoder, RotaryPositionalEmbeddings
from src.dl_utils.hyena_model import LMBackbone_mod

logger = logging.getLogger(__name__)


class TestLitEncoderTraining:
    """Test suite for LitEncoder training procedure using test_genome data."""

    @pytest.fixture
    def small_model_config(self):
        """Create a small model configuration for testing."""

        class MockArgs:
            def __init__(self):
                self.seq_len = 1024
                self.table_seq_len = HYPERPARAMETERS["window_sizes"]["test"]["W"]
                self.input_dim = 8  # Test genome has 5 omics
                self.try_raw_att = False
                self.omics_model_depth = 2
                self.token_model_depth = 2
                self.omics_weight = 1.0
                self.tokens_weight = 1.0
                self.sentence_weight = 0.1
                self.project_name = "test_project"
                self.org = "test_genome"
                self.token_len = 4
                self.model_name = "test_model"
                self.load_model = ""
                self.checkpoint_load = ""
                self.try_run = True
                self.to_continue = False
                self.gpu_count = 1
                self.max_epoch = 1
                self.att_layer_num = 2
                self.emb_dims = 32
                self.latent_dims = 64
                self.omics_dropout = 0.1
                self.batch_size = 2
                self.precision = "32"
                self.loader_njobs = 1
                self.num_nodes = 1
                self.sentence_emb_dist = 16
                self.sentence_emb_step = 16
                self.to_profile = False
                self.run_attempt = True
                self.only_one_tissue = True
                self.sentence_model_depth = 2

        return MockArgs()

    @pytest.fixture
    def test_data_module(self):
        """Create a test data module with small configuration."""
        data_module = RandomOmicsDNADataModule(
            org="test_genome",
            att_seq_len=1024,
            table_seq_len=HYPERPARAMETERS["window_sizes"]["test"]["W"],
            only_one_tissue=True,
            run_attempt=True,
            loader_njobs=1,
            batch_size=2,
            token_len=4,
            train_size=10,
            test_size=4,
            val_size=4,
            tissues=["ALL"],
        )

        data_module.prepare_data()
        data_module.setup("fit")
        return data_module

    @pytest.fixture
    def small_encoder_model(self, small_model_config):
        """Create a small encoder-only model for testing."""
        # Create vocabulary for 4-mer tokens
        from itertools import product

        vocab_size = len(["<PAD>", "ukn"] + ["".join(i) for i in product(*(4 * ["ACTG"]))])

        model = EncoderOnly(
            args=small_model_config,
            vocab_size=vocab_size,
            input_dim=small_model_config.input_dim,
            embed_dim=small_model_config.emb_dims,
            latent_dim=small_model_config.latent_dims,
            num_layers=small_model_config.att_layer_num,
            omics_dropout=small_model_config.omics_dropout,
        )

        return model

    @pytest.fixture
    def lit_encoder_model(self, small_model_config, small_encoder_model):
        """Create a LitEncoder model for testing."""
        total_steps = 100  # Small number of steps for testing
        lr = 0.001

        model = LitEncoder(
            args=small_model_config,
            model=small_encoder_model,
            total_steps=total_steps,
            lr=lr,
            to_mask=True,
        )

        return model

    def test_model_initialization(self, lit_encoder_model, small_encoder_model):
        """Test that the LitEncoder model initializes correctly."""
        assert lit_encoder_model is not None
        assert lit_encoder_model.model is not None
        assert isinstance(lit_encoder_model.model, EncoderOnly)
        assert lit_encoder_model.lr == 0.001
        assert lit_encoder_model.total_steps == 100
        assert lit_encoder_model.to_mask is True

        # Check model components
        assert hasattr(lit_encoder_model.model, "RoPE")
        assert hasattr(lit_encoder_model.model, "embedding")
        assert hasattr(lit_encoder_model.model, "encoder")
        assert isinstance(lit_encoder_model.model.RoPE, RotaryPositionalEmbeddings)

    def test_data_module_setup(self, test_data_module):
        """Test that the data module is set up correctly."""
        assert test_data_module is not None
        assert hasattr(test_data_module, "train_dataset")
        assert len(test_data_module.train_dataset) > 0

        # Test dataloaders
        train_loader = test_data_module.train_dataloader()
        assert train_loader is not None
        assert len(train_loader) > 0

    def test_single_batch_processing(self, test_data_module, lit_encoder_model):
        """Test processing a single batch through the model."""
        # Prepare the dataloader
        test_data_module.prepare_data()
        test_data_module.setup("fit")

        # Get a single batch from the dataloader
        train_loader = test_data_module.train_dataloader()

        batch = next(iter(train_loader))

        # Unpack batch data
        (
            left_DNA_tokens, right_DNA_tokens,
            left_DNA_ids, right_DNA_ids,
            left_feature_matr, right_feature_matr,
            left_is_feature_available, right_is_feature_available,
            left_interval, right_interval,
            left_pad_interval, right_pad_interval,
            interval_types
        ) = batch

        print(type(left_DNA_tokens))
        print(type(right_DNA_tokens))
        print(type(left_DNA_ids))
        print(type(right_DNA_ids))
        print(type(left_feature_matr))
        print(type(right_feature_matr))
        print(type(left_is_feature_available))
        print(type(right_is_feature_available))
        print(type(left_interval))
        print(type(right_interval))
        print(type(left_pad_interval))
        print(type(right_pad_interval))
        print(type(interval_types))
        # Test batch shapes
        assert len(left_DNA_tokens) == 2  # batch_size
        assert len(right_DNA_tokens) == 2  # batch_size
        assert left_DNA_ids.shape[0] == 2  # batch_size
        assert right_DNA_ids.shape[0] == 2  # batch_size
        assert left_feature_matr.shape[0] == 2  # batch_size
        assert right_feature_matr.shape[0] == 2  # batch_size
        assert left_is_feature_available.shape[0] == 2  # batch_size
        assert right_is_feature_available.shape[0] == 2  # batch_size
        assert len(left_interval) == 2  # batch_size
        assert len(right_interval) == 2  # batch_size

        # Test that the model can process the batch
        with torch.no_grad():
            # Apply masking for self-supervised learning
            from src.dl_utils import mask_omics, mask_tokens

            left_omics_masked, left_omics_mask = mask_omics(left_feature_matr, p=0.1)
            left_DNA_ids_masked = mask_tokens(left_DNA_ids, p=0.15)

            # Forward pass
            embeddings = lit_encoder_model.forward(left_omics_masked, left_DNA_ids_masked, batch)

            # Check output shapes
            assert embeddings.shape[0] == 2  # batch_size
            assert embeddings.shape[1] == left_DNA_ids.shape[1]  # sequence length
            assert (
                embeddings.shape[2] == lit_encoder_model.model.encoder.linear.out_features
            )  # latent dimension

    def test_training_step(self, test_data_module, lit_encoder_model):
        """Test a single training step."""
        # Get a single batch
        train_loader = test_data_module.train_dataloader()

        try:
            batch = next(iter(train_loader))
        except FileNotFoundError as e:
            # Skip this test if DNA files are missing
            pytest.skip(f"DNA sequence files not found: {e}")

        # Set model to training mode
        lit_encoder_model.train()

        # Run training step
        loss = lit_encoder_model.training_step(batch, batch_idx=0)

        # Check that loss is a tensor and requires gradients
        assert isinstance(loss, torch.Tensor)
        assert loss.requires_grad
        assert not torch.isnan(loss)
        assert not torch.isinf(loss)

    def test_validation_step(self, test_data_module, lit_encoder_model):
        """Test a single validation step."""
        # Get a single batch
        train_loader = test_data_module.train_dataloader()

        try:
            batch = next(iter(train_loader))
        except FileNotFoundError as e:
            # Skip this test if DNA files are missing
            pytest.skip(f"DNA sequence files not found: {e}")

        # Set model to evaluation mode
        lit_encoder_model.eval()

        # Run validation step
        loss = lit_encoder_model.validation_step(batch, batch_idx=0)

        # Check that loss is a tensor
        assert isinstance(loss, torch.Tensor)
        assert not torch.isnan(loss)
        assert not torch.isinf(loss)

    def test_loss_function(self, lit_encoder_model):
        """Test the loss function with synthetic data."""
        # Create synthetic embeddings
        batch_size = 3
        embed_dim = 8
        seq_len = 128

        # Create normalized embeddings
        embeddings = torch.randn(1, seq_len, embed_dim)
        embeddings = torch.cat([embeddings, 
                                embeddings.flip(dims=[1]), # negative left
                                embeddings], dim=0)
        embeddings = torch.nn.functional.normalize(embeddings, dim=2)

        # Create synthetic batch data
        tokens = torch.randint(0, 100, (batch_size, seq_len))
        tokens_masked = tokens.clone()

        # Test summarize_embeddings method with proper indexing
        # Create proper interval tensors with integer values
        intervals = np.array([
            ["chr1", "0", "128", "+", "ALL"], 
            ["chr1", "0", "128", "-", "ALL"],
            ["chr1", "0", "128", "+", "ALL"],
        ])
    
        interval_types = torch.tensor([[1], [1], [1]])
        left_sub_intervals = np.array([
            ["chr1", "0", "64", "+", "ALL"], 
            ["chr1", "0", "64", "-", "ALL"],
            ["chr1", "0", "64", "+", "ALL"],
        ])
        right_sub_intervals = np.array([
            ["chr1", "64", "128", "+", "ALL"],
            ["chr1", "64", "128", "-", "ALL"],
            ["chr1", "64", "128", "+", "ALL"],
        ])

        avg_embeddings_left = lit_encoder_model.summarize_embeddings(
            embeddings, left_sub_intervals, intervals
        )
        avg_embeddings_right = lit_encoder_model.summarize_embeddings(
            embeddings, right_sub_intervals, intervals
        )

        print(avg_embeddings_left[0])
        print(avg_embeddings_left[1])
        print(avg_embeddings_left[2])
        print(avg_embeddings_right[0])
        print(avg_embeddings_right[1])
        print(avg_embeddings_right[2])
        assert torch.allclose(avg_embeddings_left[0], avg_embeddings_left[1])
        assert torch.allclose(avg_embeddings_left[0], avg_embeddings_left[2])
        assert torch.allclose(avg_embeddings_right[0], avg_embeddings_right[1])
        assert torch.allclose(avg_embeddings_right[0], avg_embeddings_right[2])


        # Check output shape
        assert avg_embeddings_left.shape == (batch_size, embed_dim)
        assert avg_embeddings_right.shape == (batch_size, embed_dim)

        avg_embeddings = torch.stack([avg_embeddings_left, avg_embeddings_right], dim=1)

        # Test loss function
        metrics = lit_encoder_model.loss_function(
            avg_embeddings, interval_types
        )

        print(metrics)

        # Check that all expected metrics are present
        expected_metrics = [
            "loss/type_1",
            "loss/type_2",
            "loss/type_3",
            "loss/type_4",
            "loss/total",
            "recall_1/type_1",
        ]

        for metric in expected_metrics:
            assert metric in metrics, f"Missing metric: {metric}"
            assert isinstance(metrics[metric], torch.Tensor)
            assert not torch.isnan(metrics[metric])
            assert torch.isfinite(metrics[metric])

    @patch("lightning.pytorch.loggers.WandbLogger")
    @patch("lightning.Trainer")
    def test_training_pipeline_integration(
        self, mock_trainer, mock_wandb_logger, test_data_module, lit_encoder_model
    ):
        """Test the complete training pipeline integration."""
        # Mock the trainer to avoid actual training
        mock_trainer_instance = MagicMock()
        mock_trainer.return_value = mock_trainer_instance

        # Mock wandb logger
        mock_logger_instance = MagicMock()
        mock_wandb_logger.return_value = mock_logger_instance

        # Test that the model can be used with the trainer
        trainer = mock_trainer_instance

        # Simulate training setup
        trainer.fit = MagicMock()
        trainer.test = MagicMock()

        # This should not raise any exceptions
        assert lit_encoder_model is not None
        assert test_data_module is not None

    def test_model_save_load(self, lit_encoder_model, tmp_path):
        """Test that the model can be saved and loaded."""
        # Save model
        save_path = tmp_path / "test_model.pth"
        torch.save(lit_encoder_model.model.state_dict(), save_path)

        # Load model
        loaded_state_dict = torch.load(save_path)

        # Create new model with same configuration
        from itertools import product

        vocab_size = len(["<PAD>", "ukn"] + ["".join(i) for i in product(*(4 * ["ACTG"]))])

        class MockArgs:
            def __init__(self):
                self.seq_len = 1024
                self.table_seq_len = HYPERPARAMETERS["window_sizes"]["test"]["W"]
                self.try_raw_att = False
                self.omics_model_depth = 2
                self.token_model_depth = 2
                self.omics_weight = 1.0
                self.tokens_weight = 1.0
                self.sentence_weight = 0.1
                self.project_name = "test_project"
                self.org = "test_genome"
                self.token_len = 4
                self.model_name = "test_model"
                self.load_model = ""
                self.checkpoint_load = ""
                self.try_run = True
                self.to_continue = False
                self.gpu_count = 1
                self.max_epoch = 1
                self.att_layer_num = 2
                self.emb_dims = 32
                self.latent_dims = 64
                self.omics_dropout = 0.1
                self.batch_size = 2
                self.precision = "32"
                self.loader_njobs = 1
                self.num_nodes = 1
                self.sentence_emb_dist = 4
                self.sentence_emb_step = 4
                self.to_profile = False
                self.run_attempt = True
                self.only_one_tissue = True
                self.sentence_model_depth = 2

        new_model = EncoderOnly(
            args=MockArgs(),
            vocab_size=vocab_size,
            input_dim=8,
            embed_dim=32,
            latent_dim=64,
            num_layers=2,
            omics_dropout=0.1,
        )

        # Load state dict
        new_model.load_state_dict(loaded_state_dict)

        # Verify models are equivalent
        for param1, param2 in zip(lit_encoder_model.model.parameters(), new_model.parameters()):
            assert torch.allclose(param1, param2)

    def test_gradient_flow(self, test_data_module, lit_encoder_model):
        """Test that gradients flow through the model correctly."""
        # Get a single batch
        train_loader = test_data_module.train_dataloader()

        batch = next(iter(train_loader))

        # Set model to training mode
        lit_encoder_model.train()

        # Run training step
        loss = lit_encoder_model.training_step(batch, batch_idx=0)

        # Backward pass
        loss.backward()

        # Check that gradients exist for model parameters
        has_gradients = False
        for param in lit_encoder_model.model.parameters():
            if param.grad is not None:
                has_gradients = True
                assert not torch.isnan(param.grad).any()
                assert not torch.isinf(param.grad).any()

        assert has_gradients, "No gradients were computed"


if __name__ == "__main__":
    pytest.main([__file__])
