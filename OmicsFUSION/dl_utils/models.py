import torch
import torch.nn as nn

from .conv_next import ConvNeXtBlock
from .hyena_model import LMBackbone_mod
from .positional_embeddings import RotaryPositionalEmbeddings
from .utils import sparse_linear_reconstruct


class Encoder(nn.Module):
    """
    Encoder module for the autoencoder architecture.

    This encoder combines sparse omics data with embedded sequence tokens to create
    a unified latent representation. It processes two types of input:
    1. Embedded sequence tokens (from DNA/RNA sequences)
    2. Sparse omics data (gene expression, methylation, etc.)

    Architecture:
    - Linear projections to map inputs to latent dimension
    - Layer normalization for stable training
    - Transformer layers for sequence modeling (either standard or Hyena-based)
    - Residual connections between omics and sequence embeddings

    Args:
        input_dim (int): Dimension of sparse omics input features
        embed_dim (int): Dimension of sequence token embeddings
        latent_dim (int): Dimension of the latent representation
        num_heads (int): Number of attention heads (for standard transformer)
        p (float): Dropout probability
        num_layers (int): Number of transformer layers
        try_raw_att (bool): Whether to use standard transformer or Hyena backbone
    """

    def __init__(
        self, input_dim, embed_dim, latent_dim, num_heads=1, p=0.1, num_layers=1, try_raw_att=False
    ):
        super(Encoder, self).__init__()
        # Linear projection for sparse omics data
        self.sp_linear = nn.Linear(input_dim, latent_dim)
        # Linear projection for sequence embeddings
        self.linear = nn.Linear(embed_dim, latent_dim)
        # Layer normalization for stable training
        self.norm = nn.LayerNorm(latent_dim, eps=1e-6)

        # Choose between standard transformer and Hyena backbone
        if try_raw_att:
            encoder_layers = nn.TransformerEncoderLayer(
                d_model=latent_dim, nhead=num_heads, dim_feedforward=latent_dim * 2, dropout=p
            )
            self.transformer_layers = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        else:
            # Use Hyena-based backbone for more efficient sequence processing
            self.transformer_layers = LMBackbone_mod(
                n_layer=num_layers,
                d_model=latent_dim,
                d_inner=latent_dim * 2,
                layer={"d_model": latent_dim},
            )

    def forward(self, embedded, x_sp):
        # Combine sequence embeddings with omics data through residual connection
        x = self.linear(embedded) + self.sp_linear(x_sp.to_dense())
        x = self.norm(x)  # Normalize combined representation
        x = self.transformer_layers(x)  # Process through transformer layers
        return x


class Decoder(nn.Module):
    """
    Decoder module for reconstructing both omics data and sequence embeddings.

    This decoder takes the latent representation from the encoder and reconstructs
    both the original omics data and sequence token embeddings. It uses separate
    processing paths optimized for each data type:

    Omics reconstruction path:
    - Convolutional layers for local pattern recognition
    - ConvNeXt blocks for advanced feature processing
    - Linear projection to original omics dimensions

    Token reconstruction path:
    - ConvNeXt blocks optimized for sequence processing
    - Linear projection to vocabulary size for token prediction

    Args:
        latent_dim (int): Dimension of the latent representation
        output_dim (int): Dimension of reconstructed omics data
        vocab_size (int): Size of the token vocabulary
        omics_model_depth (int): Number of ConvNeXt blocks for omics reconstruction
        token_model_depth (int): Number of ConvNeXt blocks for token reconstruction
    """

    def __init__(self, latent_dim, output_dim, vocab_size, omics_model_depth, token_model_depth):
        super(Decoder, self).__init__()

        # Omics reconstruction pathway
        # Initial convolutional processing for local patterns
        self.x_recon_conv = nn.Sequential(
            nn.Conv1d(latent_dim, latent_dim, 3, padding=1),
            nn.LeakyReLU(),
            nn.Conv1d(latent_dim, latent_dim, 3, padding=1),
            nn.LeakyReLU(),
            nn.Conv1d(latent_dim, latent_dim, 3, padding=1),
        )

        # ConvNeXt blocks for advanced omics feature processing
        self.x_recon_seq = nn.ModuleList(
            [
                ConvNeXtBlock(  # (B, C, L)
                    dim=latent_dim,
                    intermediate_dim=latent_dim,
                    layer_scale_init_value=1 / omics_model_depth / 3,
                    adanorm_num_embeddings=None,
                )
                for _ in range(omics_model_depth)
            ]
        )
        # Final projection to omics output dimension
        self.x_recon_final = nn.Linear(latent_dim, output_dim)

        # Token reconstruction pathway
        # ConvNeXt blocks optimized for sequence token processing
        self.emb_rec_seq = nn.ModuleList(
            [
                ConvNeXtBlock(
                    dim=latent_dim,
                    intermediate_dim=latent_dim,
                    layer_scale_init_value=1 / token_model_depth / 3,
                    adanorm_num_embeddings=None,
                )
                for _ in range(token_model_depth)
            ]
        )
        # Final projection to vocabulary size
        self.x_emb_final = nn.Linear(latent_dim, vocab_size)

        # Layer normalization for stable outputs
        self.final_omics_norm = nn.LayerNorm(latent_dim, eps=1e-6)
        self.final_embs_norm = nn.LayerNorm(latent_dim, eps=1e-6)

    def forward(self, latent):
        # l: [N_batch, L, N_chanels]
        latent = torch.swapaxes(latent, 1, 2)  # [N_batch, N_chanels, L]

        # Omics reconstruction path
        recon_x = latent
        recon_x = self.x_recon_conv(recon_x)  # Initial conv processing
        for conv_block in self.x_recon_seq:
            recon_x = conv_block(recon_x)  # Advanced feature processing
        recon_x = torch.swapaxes(recon_x, 1, 2)  # [N_batch, L, N_chanels]
        recon_x = self.final_omics_norm(recon_x)  # Normalize before final projection
        recon_x = self.x_recon_final(recon_x)  # [N_batch,N_chanels, L]

        # Token reconstruction path
        recon_emb = latent
        for conv_block in self.emb_rec_seq:
            recon_emb = conv_block(recon_emb)  # Process for token reconstruction
        recon_emb = torch.swapaxes(recon_emb, 1, 2)  # [N_batch, L, N_chanels]
        recon_emb = self.final_embs_norm(recon_emb)  # Normalize before final projection
        recon_emb = self.x_emb_final(recon_emb)  # [N_batch,N_chanels, L]

        return recon_x, recon_emb


class DecoderFull(nn.Module):
    """
    Alternative decoder implementation using transformer layers instead of convolutional layers.

    This decoder variant uses transformer-based processing for both omics and token reconstruction,
    which may be more suitable for capturing long-range dependencies in the data. Unlike the
    convolutional decoder, this uses separate transformer stacks for each reconstruction task.

    Architecture:
    - Separate transformer stacks for omics and token reconstruction
    - Layer normalization for stable outputs
    - Linear projections to target dimensions

    This approach may be preferred when:
    - Long-range dependencies are crucial
    - Sequence order matters significantly
    - Computational resources allow for transformer processing

    Args:
        latent_dim (int): Dimension of the latent representation
        output_dim (int): Dimension of reconstructed omics data
        vocab_size (int): Size of the token vocabulary
        omics_model_depth (int): Number of transformer layers for omics reconstruction
        token_model_depth (int): Number of transformer layers for token reconstruction
    """

    def __init__(self, latent_dim, output_dim, vocab_size, omics_model_depth, token_model_depth):
        super(DecoderFull, self).__init__()

        # Transformer stack for omics reconstruction
        self.transformer_layers_omics = LMBackbone_mod(
            n_layer=omics_model_depth,
            d_model=latent_dim,
            d_inner=latent_dim * 2,
            layer={"d_model": latent_dim},
        )

        # Transformer stack for token reconstruction
        self.transformer_layers_tokens = LMBackbone_mod(
            n_layer=token_model_depth,
            d_model=latent_dim,
            d_inner=latent_dim * 2,
            layer={"d_model": latent_dim},
        )

        # Normalization layers for stable outputs
        self.final_omics_norm = nn.LayerNorm(latent_dim, eps=1e-6)
        self.final_embs_norm = nn.LayerNorm(latent_dim, eps=1e-6)

        # Final projection layers
        self.x_emb_final = nn.Linear(latent_dim, vocab_size)
        self.x_omics_final = nn.Linear(latent_dim, output_dim)

    def forward(self, latent):
        # l: [N_batch, L, N_chanels]

        # Omics reconstruction through transformer processing
        recon_omics = self.transformer_layers_omics(latent)
        recon_omics = self.final_omics_norm(recon_omics)
        recon_omics = self.x_omics_final(recon_omics)

        # Token reconstruction through transformer processing
        recon_emb = self.transformer_layers_tokens(latent)
        recon_emb = self.final_embs_norm(recon_emb)
        recon_emb = self.x_emb_final(recon_emb)

        return recon_omics, recon_emb


class AutoEncoder(nn.Module):
    """
    Complete autoencoder architecture for multi-modal genomic data processing.

    This autoencoder is designed to process and integrate multiple types of genomic data:
    1. DNA/RNA sequence tokens (discrete)
    2. Omics data (continuous, often sparse)

    Key features:
    - Rotary positional embeddings for better sequence understanding
    - Token embedding layer for sequence processing
    - Integrated encoder-decoder architecture
    - Support for both convolutional and transformer-based processing

    The model learns joint representations that capture both sequence patterns
    and omics profiles, enabling tasks like:
    - data imputation and denoising
    - Cross-modal prediction
    - Latent space analysis
    - Feature extraction for downstream tasks

    Args:
        args: Configuration object containing model hyperparameters
        vocab_size (int): Size of the token vocabulary
        input_dim (int): Dimension of omics input features
        embed_dim (int): Dimension of token embeddings
        latent_dim (int): Dimension of the latent representation
        num_layers (int): Number of encoder layers
        omics_dropout (float): Dropout rate for omics processing
    """

    def __init__(
        self, args, vocab_size, input_dim, embed_dim, latent_dim, num_layers=3, omics_dropout=0.1
    ):
        super(AutoEncoder, self).__init__()
        self.args = args

        # Rotary positional embeddings for better sequence position encoding
        # self.position_embedding = nn.Embedding(int(self.args.seq_len), embed_dim)
        self.RoPE = RotaryPositionalEmbeddings(dim=embed_dim, max_seq_len=65536)

        # Token embedding layer for sequence processing
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        # Encoder for creating joint latent representations
        self.encoder = Encoder(
            input_dim, embed_dim, latent_dim, num_layers=num_layers, try_raw_att=args.try_raw_att
        )

        # Decoder for reconstructing both omics and sequence data
        self.decoder = Decoder(
            latent_dim,
            input_dim,
            vocab_size,
            int(args.omics_model_depth),
            int(args.token_model_depth),
        )

    def forward(self, x_sp, tokens):
        # Apply rotary positional embeddings to token embeddings
        # position_ids = torch.arange(int(self.args.seq_len), dtype=torch.long, device=x_sp.device)
        # position_ids = position_ids.unsqueeze(0).expand_as(tokens)
        embedded = self.RoPE(self.embedding(tokens)[:, :, None, :])[:, :, 0, :]

        # Encode both omics and sequence data into joint latent space
        latent_x = self.encoder(embedded, x_sp)

        # Decode latent representation back to original data types
        recon_x, recon_emb = self.decoder(latent_x)

        # Optional: Additional processing for sentence-level representations
        # sentence_x = torch.swapaxes(latent_x, 1, 2)
        # for conv_block in self.sentence_enc:
        #     sentence_x = conv_block(sentence_x)
        # sentence_x = torch.swapaxes(sentence_x, 1, 2)

        return recon_x, recon_emb, latent_x, None  # sentence_x


class EncoderOnly(nn.Module):
    """
    Encoder-only architecture for multi-modal genomic data processing.

    This encoder-only model is similar to AutoEncoder but focuses solely on creating
    joint latent representations without reconstruction. It processes and integrates:
    1. DNA/RNA sequence tokens (discrete)
    2. Omics data (continuous, often sparse)

    Key features:
    - Rotary positional embeddings for better sequence understanding
    - Token embedding layer for sequence processing
    - Encoder for joint representation learning
    - Optional ConvNeXt blocks for strand-specific processing.
    - No decoder - returns only latent embeddings

    Perfect for tasks like:
    - Feature extraction for downstream tasks
    - Representation learning
    - Classification tasks
    - Clustering and dimensionality reduction
    - Transfer learning

    Args:
        args: Configuration object containing model hyperparameters
        vocab_size (int): Size of the token vocabulary
        input_dim (int): Dimension of omics input features
        embed_dim (int): Dimension of token embeddings
        latent_dim (int): Dimension of the latent representation
        num_layers (int): Number of encoder layers
        omics_dropout (float): Dropout rate for omics processing
        use_conv_next (bool): If True, adds strand-specific ConvNeXt blocks. Defaults to False.
    """

    def __init__(
        self,
        args,
        vocab_size,
        input_dim,
        embed_dim,
        latent_dim,
        num_layers=3,
        omics_dropout=0.1,
        use_conv_next=False,
    ):
        super(EncoderOnly, self).__init__()
        self.args = args
        self.use_conv_next = use_conv_next

        # Rotary positional embeddings for better sequence position encoding
        self.RoPE = RotaryPositionalEmbeddings(dim=embed_dim, max_seq_len=65536)

        # Token embedding layer for sequence processing
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        # Encoder for creating joint latent representations
        self.encoder = Encoder(
            input_dim, embed_dim, latent_dim, num_layers=num_layers, try_raw_att=args.try_raw_att
        )

        if self.use_conv_next:
            self.conv_next_plus = nn.Sequential(
                *[
                    ConvNeXtBlock(
                        dim=latent_dim,
                        intermediate_dim=latent_dim,
                        layer_scale_init_value=1 / 3 / 3,
                        adanorm_num_embeddings=None,
                    )
                    for _ in range(args.conv_next_depth)
                ]
            )

            self.conv_next_minus = nn.Sequential(
                *[
                    ConvNeXtBlock(
                        dim=latent_dim,
                        intermediate_dim=latent_dim,
                        layer_scale_init_value=1 / 3 / 3,
                        adanorm_num_embeddings=None,
                    )
                    for _ in range(args.conv_next_depth)
                ]
            )

    def forward(self, x_sp, tokens, intervals):
        """
        Forward pass that returns only latent embeddings.

        Args:
            x_sp: Sparse omics data # [batch_size, omics_dim, seq_len]
            tokens: Sequence tokens # [batch_size, seq_len]
            intervals: ndarray with interval information. # [batch_size, 5]

        Returns:
            latent_x: Joint latent representation [batch_size, seq_len, latent_dim]
        """
        embedded = self.embedding(tokens)[:, :, None, :]  # [batch_size, seq_len, 1, embed_dim]
        # Apply rotary positional embeddings to token embeddings
        embedded = self.RoPE(embedded)[:, :, 0, :]  # [batch_size, seq_len, embed_dim]
        # Encode both omics and sequence data into joint latent space
        latent_x = self.encoder(embedded, x_sp)  # [batch_size, seq_len, latent_dim]

        if self.use_conv_next:
            latent_x_t = torch.swapaxes(latent_x, 1, 2)  # [B, C, L]
            plus_mask = torch.tensor(intervals[:, 3] == "+", dtype=torch.bool)[:, None, None].to(latent_x.device)  # [B, 1, 1]
            minus_mask = torch.tensor(intervals[:, 3] == "-", dtype=torch.bool)[:, None, None].to(latent_x.device)  # [B, 1, 1]

            conv_out = (
                self.conv_next_plus(latent_x_t) * plus_mask +
                self.conv_next_minus(latent_x_t) * minus_mask
            )  # [B, C, L]
            conv_out = torch.swapaxes(conv_out, 1, 2)  # [B, L, C]
            latent_x = conv_out

        return latent_x
