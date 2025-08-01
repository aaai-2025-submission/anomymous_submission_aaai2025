import torch

from ..config import UKN_TOKEN


def _filter_sparse(matrix, filter_matrix):
    """
    Filter a sparse tensor based on a boolean filter matrix.

    Args:
        matrix: Sparse COO tensor to filter
        filter_matrix: Boolean tensor indicating which elements to keep

    Returns:
        Filtered sparse tensor
    """
    ind = matrix.indices()
    sp_mask = filter_matrix[ind[0], ind[2]]
    new_ind = ind[:, sp_mask]
    new_val = matrix.values()[sp_mask]
    return torch.sparse_coo_tensor(new_ind, new_val, matrix.size(), device=matrix.device).coalesce()


def mask_tokens(matrix, p=0.15, gap=7):
    """
    Mask tokens in a matrix by replacing them with unknown tokens.

    Args:
        matrix: Input token matrix
        p (float): Probability of masking
        gap (int): Size of masking gap

    Returns:
        Matrix with masked tokens
    """
    if p == 0.0:
        return matrix
    inp_shape = matrix.shape
    matrix = matrix.clone().flatten()
    num_mask = int(p * len(matrix) / gap)
    mask_indices = torch.randperm(len(matrix))[:num_mask]
    mask_indices = torch.concatenate([mask_indices + i for i in range(gap)])
    mask_indices = mask_indices[mask_indices < len(matrix)]
    matrix[mask_indices] = UKN_TOKEN  # ukn tokens
    return matrix.reshape(inp_shape)


def mask_omics(matrix, p=0.1):
    """
    Mask omics data by randomly setting elements to zero.

    Args:
        matrix: Input omics data matrix (can be sparse or dense) # [batch_size, n_features, n_genes]
        p (float): Probability of masking

    Returns:
        tuple: (masked_matrix, mask) where mask indicates unmasked elements
    """
    if p == 0.0:
        return matrix, torch.ones_like(matrix, dtype=torch.bool)
    matrix = matrix.clone()
    num_mask = int(p * matrix.shape[0] * matrix.shape[2])
    mask_indices = torch.randperm(matrix.shape[0] * matrix.shape[2])[:num_mask]
    y_ids = mask_indices // matrix.shape[2]
    x_ids = mask_indices % matrix.shape[2]
    mask = torch.ones((matrix.shape[0], matrix.shape[2]), dtype=torch.bool, device=matrix.device)
    mask[y_ids, x_ids] = False
    if matrix.is_sparse:
        matrix = _filter_sparse(matrix, mask)
    else:
        matrix[y_ids, :, x_ids] = 0

    return matrix, mask
