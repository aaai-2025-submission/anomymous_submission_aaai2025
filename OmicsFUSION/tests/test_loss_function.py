import logging

import numpy as np
import pytest
import torch

from src.dl_utils import LitEncoder

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_test_embeddings(batch_size=8, embed_dim=64):
    """
    Create test embeddings where:
    1. Left and right vectors are identical (cosine similarity = 1)
    2. Interval types follow a repeating pattern of 1, 2, 3, 4
    3. Non identical vectors are orthogonal (cosine similarity = 0)
    4. Type 4 antiparallel vectors are identical (cosine similarity = 1)
    """
    if batch_size * 2 > embed_dim:
        raise ValueError(f"Batch size {batch_size} must be at least half the embedding dimension {embed_dim}")

    # Create random base vectors
    base_vectors = torch.randn(batch_size, embed_dim) # [batch_size, embed_dim]
    Q, R = torch.linalg.qr(base_vectors.T, mode='reduced') # [embed_dim, batch_size], [embed_dim, embed_dim]
    base_vectors = Q.T[:batch_size, :] # [batch_size, embed_dim]

    # Create identical left and right vectors
    avg_embeddings = torch.stack([base_vectors, base_vectors], dim=1)  # [batch_size, 2, embed_dim]

    # Create interval types with repeating pattern 1, 2, 3, 4
    interval_types = torch.tensor([[1], [2], [3], [4]] * (batch_size // 4 + 1))[:batch_size]

    return avg_embeddings, interval_types


@pytest.fixture
def model():
    """Fixture to create model instance."""
    model = LitEncoder(None, None, 1000, 0.001)
    model.tau = 1.0
    return model


@pytest.fixture
def test_data():
    """Fixture to create test data."""
    avg_embeddings, interval_types = create_test_embeddings(batch_size=8, embed_dim=64)
    tokens = torch.zeros(8, 100)  # [batch_size, seq_len]
    tokens_masked = torch.zeros(8, 100)  # [batch_size, seq_len]
    return avg_embeddings, tokens, tokens_masked, interval_types


def test_loss_calculation(model, test_data):
    """Test that loss calculation returns expected metrics."""
    avg_embeddings, tokens, tokens_masked, interval_types = test_data

    metrics = model.loss_function(avg_embeddings, interval_types)

    print(f"Test metrics: {metrics}")

    # Verify that all expected metrics are present
    assert "loss/type_1" in metrics
    assert "loss/type_2" in metrics
    assert "loss/type_3" in metrics
    assert "loss/type_4" in metrics
    assert "loss/total" in metrics

    # Verify that all recall metrics are 1
    assert np.isclose(metrics["recall_1/type_1"].detach().cpu().numpy(), 1)
    assert np.isclose(metrics["recall_1/type_2"].detach().cpu().numpy(), 1)
    assert np.isclose(metrics["recall_1/type_3"].detach().cpu().numpy(), 1)
    assert np.isclose(metrics["recall_1/type_4"].detach().cpu().numpy(), 1)

    assert np.isclose(metrics["recall_5/type_1"].detach().cpu().numpy(), 1)
    assert np.isclose(metrics["recall_5/type_2"].detach().cpu().numpy(), 1)
    assert np.isclose(metrics["recall_5/type_3"].detach().cpu().numpy(), 1)
    assert np.isclose(metrics["recall_5/type_4"].detach().cpu().numpy(), 1)


def test_vector_similarities(test_data):
    """Test that left and right vectors are identical."""
    avg_embeddings, _, _, _ = test_data
    left_vecs, right_vecs = avg_embeddings.unbind(dim=1)
    cosine_sims = torch.einsum("bd,bd->b", left_vecs, right_vecs)

    # Check that all cosine similarities are close to 1
    assert torch.allclose(cosine_sims, torch.ones_like(cosine_sims))
