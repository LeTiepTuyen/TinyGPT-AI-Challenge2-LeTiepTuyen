

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    """
    Multi-head self-attention mechanism.
    Allows the model to attend to different parts of the sequence simultaneously.
    """

    def __init__(self, embed_dim, num_heads, dropout=0.1, context_length=256):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # Linear projections for queries, keys, and values
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.dropout = nn.Dropout(dropout)

        # Causal mask to prevent attending to future tokens
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1).bool()
        )

    def forward(self, x):
        batch_size, seq_len, embed_dim = x.shape

        # Project to queries, keys, values
        qkv = self.qkv_proj(x)

        # Split into Q, K, V and reshape for multi-head attention
        qkv = qkv.reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch, heads, seq_len, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Scaled dot-product attention
        # scores = (Q @ K^T) / sqrt(head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Apply causal mask (prevent looking at future tokens)
        scores = scores.masked_fill(self.mask[:seq_len, :seq_len], float('-inf'))

        # Apply softmax to get attention weights
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention weights to values
        attn_output = torch.matmul(attn_weights, v)

        # Reshape and project output
        attn_output = attn_output.permute(0, 2, 1, 3).contiguous()
        attn_output = attn_output.reshape(batch_size, seq_len, embed_dim)
        output = self.out_proj(attn_output)

        return output


class FeedForward(nn.Module):
    """
    Position-wise feed-forward network.
    Applies two linear transformations with GELU activation in between.
    """

    def __init__(self, embed_dim, ff_dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, ff_dim)
        self.fc2 = nn.Linear(ff_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = F.gelu(x)  # GELU activation (used in GPT models)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """
    A single Transformer block consisting of:
    - Multi-head self-attention with residual connection and layer norm
    - Feed-forward network with residual connection and layer norm
    """

    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1, context_length=256):
        super().__init__()
        self.attention = MultiHeadAttention(embed_dim, num_heads, dropout, context_length)
        self.ff = FeedForward(embed_dim, ff_dim, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Self-attention with residual connection (pre-norm architecture)
        attn_output = self.attention(self.norm1(x))
        x = x + self.dropout(attn_output)

        # Feed-forward with residual connection
        ff_output = self.ff(self.norm2(x))
        x = x + self.dropout(ff_output)

        return x


class GPTModel(nn.Module):
    """
    Main GPT model class.

    Architecture:
    1. Token embeddings + Positional embeddings
    2. Stack of Transformer blocks
    3. Final layer norm
    4. Language modeling head (projects to vocabulary)
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        # Token embeddings
        self.token_embedding = nn.Embedding(config['vocab_size'], config['embed_dim'])

        # Positional embeddings (learned)
        self.pos_embedding = nn.Embedding(config['context_length'], config['embed_dim'])

        # Dropout for embeddings
        self.dropout = nn.Dropout(config['dropout'])

        # Stack of Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=config['embed_dim'],
                num_heads=config['num_heads'],
                ff_dim=config['ff_dim'],
                dropout=config['dropout'],
                context_length=config['context_length']
            )
            for _ in range(config['num_layers'])
        ])

        # Final layer normalization
        self.norm = nn.LayerNorm(config['embed_dim'])

        # Language modeling head
        self.lm_head = nn.Linear(config['embed_dim'], config['vocab_size'], bias=False)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Initialize weights using normal distribution"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids):
        """
        Forward pass through the model.

        Args:
            input_ids: Token indices of shape (batch_size, seq_len)

        Returns:
            logits: Predictions of shape (batch_size, seq_len, vocab_size)
        """
        batch_size, seq_len = input_ids.shape

        # Get token embeddings
        token_embeds = self.token_embedding(input_ids)

        # Get positional embeddings
        positions = torch.arange(0, seq_len, device=input_ids.device)
        pos_embeds = self.pos_embedding(positions)

        # Combine token and positional embeddings
        x = token_embeds + pos_embeds
        x = self.dropout(x)

        # Pass through Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Final layer norm
        x = self.norm(x)

        # Project to vocabulary size
        logits = self.lm_head(x)

        return logits

    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Generate new tokens autoregressively.

        Args:
            idx: Starting token indices of shape (batch_size, seq_len)
            max_new_tokens: Number of tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_k: If set, only sample from top k most likely tokens

        Returns:
            Generated token indices of shape (batch_size, seq_len + max_new_tokens)
        """
        self.eval()
        with torch.no_grad():
            for _ in range(max_new_tokens):
                # Crop context if it exceeds model's context length
                idx_cond = idx if idx.size(1) <= self.config['context_length'] else idx[:, -self.config['context_length']:]

                # Get predictions
                logits = self(idx_cond)

                # Focus on last time step and apply temperature
                logits = logits[:, -1, :] / temperature

                # Optionally apply top-k filtering
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float('-inf')

                # Convert logits to probabilities
                probs = F.softmax(logits, dim=-1)

                # Sample from the distribution
                idx_next = torch.multinomial(probs, num_samples=1)

                # Append to sequence
                idx = torch.cat([idx, idx_next], dim=1)

        return idx


def create_tiny_gpt(vocab_size):
    """
    Create a Tiny GPT model with small hyperparameters suitable for CPU training.

    Args:
        vocab_size: Size of the vocabulary

    Returns:
        GPTModel instance
    """
    config = {
        'vocab_size': vocab_size,
        'context_length': 256,      # Maximum sequence length
        'embed_dim': 256,            # Embedding dimension
        'num_heads': 4,              # Number of attention heads
        'num_layers': 4,             # Number of Transformer blocks
        'ff_dim': 1024,              # Feed-forward hidden dimension (4x embed_dim)
        'dropout': 0.1,              # Dropout probability
    }

    model = GPTModel(config)

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Created Tiny GPT with {num_params:,} parameters")
    print(f"Configuration: {config}")

    return model


if __name__ == "__main__":
    # Test the model
    print("Testing Tiny GPT Model...")
    print("-" * 70)

    # Create a small model for testing
    vocab_size = 5000
    model = create_tiny_gpt(vocab_size)

    # Create dummy input
    batch_size = 2
    seq_len = 64
    dummy_input = torch.randint(0, vocab_size, (batch_size, seq_len))

    print(f"\nInput shape: {dummy_input.shape}")

    # Forward pass
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")
    print(f"Expected shape: (batch_size={batch_size}, seq_len={seq_len}, vocab_size={vocab_size})")

    # Test generation
    print("\nTesting text generation...")
    start_tokens = torch.randint(0, vocab_size, (1, 10))
    generated = model.generate(start_tokens, max_new_tokens=20, temperature=1.0)
    print(f"Generated sequence length: {generated.shape[1]} (started with 10, generated 20 more)")

    print("\n" + "-" * 70)
    print("Model architecture test passed!")