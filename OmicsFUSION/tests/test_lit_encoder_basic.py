#!/usr/bin/env python3
"""
Basic tests for LitEncoder functionality without requiring test_genome data.

This test file focuses on testing the core LitEncoder functionality
using synthetic data to avoid dependencies on external data files.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src.dl_utils import EncoderOnly, LitEncoder, RotaryPositionalEmbeddings


class TestLitEncoderBasic:
    """Basic test suite for LitEncoder functionality using synthetic data."""

    @pytest.fixture
    def small_model_config(self):
        """Create a small model configuration for testing."""

        class MockArgs:
            def __init__(self):
                self.seq_len = 1024
                self.table_seq_len = 4096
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
    def small_encoder_model(self, small_model_config):
        """Create a small encoder-only model for testing."""
        # Create vocabulary for 4-mer tokens
        from itertools import product

        vocab_size = len(["<PAD>", "ukn"] + ["".join(i) for i in product(*(4 * ["ACTG"]))])

        model = EncoderOnly(
            args=small_model_config,
            vocab_size=vocab_size,
            input_dim=32,  # Small input dimension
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

    def test_model_forward_pass(self, lit_encoder_model):
        """Test that the model can perform a forward pass with synthetic data."""
        batch_size = 2
        seq_len = 100
        input_dim = 32

        # Create synthetic input data
        x_sp = torch.randn(batch_size, seq_len, input_dim).to_sparse()
        tokens = torch.randint(0, 100, (batch_size, seq_len))

        # Test forward pass
        with torch.no_grad():
            embeddings = lit_encoder_model.forward(x_sp, tokens, None)

            # Check output shape
            assert embeddings.shape[0] == batch_size
            assert embeddings.shape[1] == seq_len
            assert embeddings.shape[2] == lit_encoder_model.model.encoder.linear.out_features

    def test_loss_function(self, lit_encoder_model):
        """Test the loss function with synthetic data."""
        # Create synthetic embeddings
        batch_size = 4
        embed_dim = 32
        seq_len = 100

        # Create normalized embeddings
        embeddings = torch.randn(batch_size, seq_len, embed_dim)
        embeddings = torch.nn.functional.normalize(embeddings, dim=2)

        # Create synthetic batch data
        tokens = torch.randint(0, 100, (batch_size, seq_len))
        tokens_masked = tokens.clone()
        interval_type = torch.tensor([[1], [2], [3], [4]])  # Different interval types

        # Create simple averaged embeddings
        left_avg_embeddings = embeddings[:, :25, :].mean(dim=1)  # Average first 25 positions
        right_avg_embeddings = embeddings[:, 25:50, :].mean(dim=1)  # Average positions 25-50
        avg_embeddings = torch.stack([left_avg_embeddings, right_avg_embeddings], dim=1)

        # Check output shape
        assert avg_embeddings.shape == (batch_size, 2, embed_dim)

        # Test loss function
        metrics = lit_encoder_model.loss_function(
            avg_embeddings, interval_type
        )

        # Check that all expected metrics are present
        expected_metrics = [
            "loss/type_1",
            "loss/type_2",
            "loss/type_3",
            "loss/type_4",
            "loss/total",
            "recall_1/type_1",
            "recall_1/type_2",
            "recall_1/type_3",
            "recall_1/type_4",
        ]

        for metric in expected_metrics:
            assert metric in metrics, f"Missing metric: {metric}"
            assert isinstance(metrics[metric], torch.Tensor)
            assert not torch.isnan(metrics[metric])

    def test_optimizer_configuration(self, lit_encoder_model):
        """Test that the optimizer is configured correctly."""
        optimizers_schedulers = lit_encoder_model.configure_optimizers()

        # configure_optimizers returns a list of optimizers and a list of schedulers
        assert len(optimizers_schedulers) == 2
        optimizers, schedulers = optimizers_schedulers

        # Check optimizer
        assert len(optimizers) == 1
        optimizer = optimizers[0]
        assert optimizer is not None
        assert isinstance(optimizer, torch.optim.AdamW)
        assert optimizer.param_groups[0]["lr"] == 0.000001

        # Check scheduler
        assert len(schedulers) == 1
        scheduler = schedulers[0]
        assert scheduler is not None

        # Check scheduler type
        from src.dl_utils import CosineAnnealingWarmupRestarts

        assert isinstance(scheduler, CosineAnnealingWarmupRestarts)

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
                self.table_seq_len = 4096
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

        new_model = EncoderOnly(
            args=MockArgs(),
            vocab_size=vocab_size,
            input_dim=32,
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

    def test_gradient_flow(self, lit_encoder_model):
        """Test that gradients flow through the model correctly."""
        batch_size = 2
        seq_len = 100
        input_dim = 32

        # Create synthetic input data
        x_sp = torch.randn(batch_size, seq_len, input_dim).to_sparse()
        tokens = torch.randint(0, 100, (batch_size, seq_len))

        # Set model to training mode
        lit_encoder_model.train()

        # Forward pass
        embeddings = lit_encoder_model.forward(x_sp, tokens, None)

        # Create a simple loss (sum of embeddings)
        loss = embeddings.sum()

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

    def test_memory_efficiency(self, lit_encoder_model):
        """Test that the model is memory efficient."""
        # Get initial memory usage
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            initial_memory = torch.cuda.memory_allocated()
        else:
            initial_memory = 0

        batch_size = 2
        seq_len = 100
        input_dim = 32

        # Create synthetic input data
        x_sp = torch.randn(batch_size, seq_len, input_dim).to_sparse()
        tokens = torch.randint(0, 100, (batch_size, seq_len))

        # Run forward pass
        lit_encoder_model.train()
        embeddings = lit_encoder_model.forward(x_sp, tokens, None)
        loss = embeddings.sum()
        loss.backward()

        # Check memory usage
        if torch.cuda.is_available():
            final_memory = torch.cuda.memory_allocated()
            memory_increase = final_memory - initial_memory

            # Memory increase should be reasonable (less than 1GB for small model)
            assert (
                memory_increase < 1024 * 1024 * 1024
            ), f"Memory usage increased by {memory_increase / 1024 / 1024:.2f} MB"

        # Clean up
        del loss, embeddings
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def test_rope_embeddings(self, lit_encoder_model):
        """Test that RoPE embeddings work correctly."""
        # Test RoPE component
        rope = lit_encoder_model.model.RoPE

        # Create test input with correct dimensions
        # RoPE expects input of shape [batch_size, seq_len, embed_dim]
        batch_size = 2
        seq_len = 50
        embed_dim = rope.dim

        x = torch.randn(batch_size, seq_len, 1, embed_dim)

        # Apply RoPE
        with torch.no_grad():
            x_rope = rope(x)

            # Check output shape
            assert x_rope.shape == x.shape
            assert not torch.isnan(x_rope).any()
            assert not torch.isinf(x_rope).any()

    def test_embedding_layer(self, lit_encoder_model):
        """Test that the embedding layer works correctly."""
        # Test embedding component
        embedding = lit_encoder_model.model.embedding

        # Create test input
        batch_size = 2
        seq_len = 50
        tokens = torch.randint(0, embedding.num_embeddings, (batch_size, seq_len))

        # Apply embedding
        with torch.no_grad():
            embedded = embedding(tokens)

            # Check output shape
            assert embedded.shape == (batch_size, seq_len, embedding.embedding_dim)
            assert not torch.isnan(embedded).any()
            assert not torch.isinf(embedded).any()


if __name__ == "__main__":
    pytest.main([__file__])
