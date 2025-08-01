import numpy as np
import torch


def ceil_pow2(num):
    """
    Compute the smallest power of 2 that is greater than or equal to num.

    Args:
        num: Input number

    Returns:
        Smallest power of 2 >= num
    """
    return int(2 ** np.ceil(np.log2(num)))


def binary_mcc(input, target):
    """
    Computes the Matthews Correlation Coefficient (MCC) for binary classification.

    Args:
        input (torch.Tensor): The predicted binary tensor. Should be of shape (N,) and contain values 0 or 1.
        target (torch.Tensor): The ground truth binary tensor. Should be of shape (N,) and contain values 0 or 1.

    Returns:
        mcc (torch.Tensor): The MCC value as a scalar tensor.
    """
    input = input.view(-1).int()
    target = target.view(-1).int()

    tp = (input * target).sum()
    tn = ((1 - input) * (1 - target)).sum()
    fp = (input * (1 - target)).sum()
    fn = ((1 - input) * target).sum()

    numerator = (tp * tn) - (fp * fn)
    denominator = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)

    if denominator == 0:
        return torch.tensor(0.0, device=input.device)

    denominator = torch.sqrt(denominator)
    mcc = 1.0 * numerator / denominator
    return mcc

def sparse_linear_reconstruct(sparse_input, weight, bias=None):
    """
    Reconstruct sparse tensor as 2D by adjusting indices
    """
    original_dtype = sparse_input.dtype
    batch_size, seq_len, input_dim = sparse_input.shape
    output_dim = weight.shape[0]
    
    # Get sparse tensor components
    indices = sparse_input.indices()  # [3, nnz] for 3D tensor
    values = sparse_input.values()    # [nnz]
    
    # Convert 3D indices to 2D indices
    # Original: [batch_idx, seq_idx, feature_idx]
    # New: [batch_idx * seq_len + seq_idx, feature_idx]
    batch_indices = indices[0]
    seq_indices = indices[1]
    feature_indices = indices[2]
    
    new_row_indices = batch_indices * seq_len + seq_indices
    new_indices = torch.stack([new_row_indices, feature_indices])
    
    # Create 2D sparse tensor
    sparse_2d = torch.sparse_coo_tensor(
        new_indices, 
        values, 
        size=(batch_size * seq_len, input_dim),
        device=sparse_input.device
    )
    
    # Apply linear transformation within a float32 context to avoid bf16 unsupported op
    with torch.autocast(device_type=sparse_input.device.type, dtype=torch.float32):
        output_2d = torch.sparse.mm(sparse_2d.to(torch.float32), weight.t().to(torch.float32))
        
        if bias is not None:
            output_2d = output_2d + bias.to(torch.float32)
    
    # Convert back to 3D (as dense since sparse reshape isn't supported)
    output_3d = output_2d.view(batch_size, seq_len, output_dim)
    
    return output_3d.to(original_dtype)