"""
Tokenizer utilities for the Tiny GPT model.
Uses tiktoken (OpenAI's BPE tokenizer) for efficient tokenization.
"""

import tiktoken
import torch


class SimpleTokenizer:
    """
    Simple wrapper around tiktoken for text tokenization.
    Uses GPT-2 BPE encoding which is suitable for general text.
    """

    def __init__(self, encoding_name="gpt2"):
        """
        Initialize tokenizer.

        Args:
            encoding_name: Name of the tiktoken encoding to use
                          ("gpt2" is a good default for general text)
        """
        self.encoding = tiktoken.get_encoding(encoding_name)
        self.vocab_size = self.encoding.n_vocab

        print(f"Initialized tokenizer: {encoding_name}")
        print(f"Vocabulary size: {self.vocab_size:,}")

    def encode(self, text):
        """
        Encode text to token IDs.

        Args:
            text: String to encode

        Returns:
            List of token IDs
        """
        return self.encoding.encode(text, allowed_special=set())

    def decode(self, token_ids):
        """
        Decode token IDs back to text.

        Args:
            token_ids: List or tensor of token IDs

        Returns:
            Decoded string
        """
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        return self.encoding.decode(token_ids)

    def encode_batch(self, texts):
        """
        Encode a batch of texts.

        Args:
            texts: List of strings

        Returns:
            List of token ID lists
        """
        return [self.encode(text) for text in texts]

    def decode_batch(self, token_ids_batch):
        """
        Decode a batch of token ID sequences.

        Args:
            token_ids_batch: List of token ID lists

        Returns:
            List of decoded strings
        """
        return [self.decode(ids) for ids in token_ids_batch]


class TextDataset(torch.utils.data.Dataset):
    """
    Dataset for language modeling.
    Creates sequences of fixed length for training.
    """

    def __init__(self, text_file, tokenizer, context_length=256, stride=128):
        """
        Initialize dataset.

        Args:
            text_file: Path to text file
            tokenizer: SimpleTokenizer instance
            context_length: Length of each training sequence
            stride: Step size for creating sequences (smaller = more overlap)
        """
        print(f"Loading dataset from {text_file}...")

        # Read text
        with open(text_file, 'r', encoding='utf-8') as f:
            text = f.read()

        print(f"Text length: {len(text):,} characters")

        # Tokenize
        print("Tokenizing text...")
        self.token_ids = tokenizer.encode(text)
        print(f"Number of tokens: {len(self.token_ids):,}")

        # Create sequences
        self.sequences = []
        for i in range(0, len(self.token_ids) - context_length, stride):
            seq = self.token_ids[i:i + context_length + 1]  # +1 for target
            if len(seq) == context_length + 1:
                self.sequences.append(seq)

        print(f"Created {len(self.sequences):,} training sequences")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        """
        Get a training example.

        Returns:
            input_ids: Input token sequence
            target_ids: Target token sequence (shifted by 1)
        """
        seq = self.sequences[idx]
        input_ids = torch.tensor(seq[:-1], dtype=torch.long)
        target_ids = torch.tensor(seq[1:], dtype=torch.long)
        return input_ids, target_ids


def create_dataloaders(text_file, tokenizer, context_length=256, batch_size=8,
                       train_split=0.9, stride=128):
    """
    Create training and validation dataloaders.

    Args:
        text_file: Path to text file
        tokenizer: SimpleTokenizer instance
        context_length: Length of each sequence
        batch_size: Batch size for training
        train_split: Fraction of data for training
        stride: Step size for creating sequences

    Returns:
        train_loader, val_loader
    """
    # Load dataset
    dataset = TextDataset(text_file, tokenizer, context_length, stride)

    # Split into train and validation
    train_size = int(train_split * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    print(f"\nDataset split:")
    print(f"  Training sequences: {len(train_dataset):,}")
    print(f"  Validation sequences: {len(val_dataset):,}")

    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Use 0 for Windows compatibility
        pin_memory=False
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    return train_loader, val_loader


if __name__ == "__main__":
    # Test tokenizer
    print("Testing Tokenizer...")
    print("-" * 70)

    tokenizer = SimpleTokenizer()

    # Test encoding and decoding
    test_text = "Welcome to Paris, the City of Light. This is a test of the tokenizer."
    print(f"\nOriginal text: {test_text}")

    tokens = tokenizer.encode(test_text)
    print(f"Encoded tokens: {tokens[:20]}... (showing first 20)")
    print(f"Number of tokens: {len(tokens)}")

    decoded = tokenizer.decode(tokens)
    print(f"Decoded text: {decoded}")
    print(f"Match: {decoded == test_text}")

    print("\n" + "-" * 70)
    print("Tokenizer test passed!")