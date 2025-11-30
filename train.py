"""
Training script for Tiny GPT on Tourism dataset.

This script:
1. Loads tourism text data
2. Creates train/validation split
3. Trains the model for specified steps
4. Logs loss and perplexity
5. Saves the trained model
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import math
import time
from pathlib import Path

from model import create_tiny_gpt
from tokenizer import SimpleTokenizer, create_dataloaders


def calculate_loss(model, data_loader, device, max_batches=None):
    """
    Calculate average loss on a dataset.

    Args:
        model: GPT model
        data_loader: DataLoader for the dataset
        device: Device to run on
        max_batches: Maximum number of batches to evaluate (None = all)

    Returns:
        Average loss
    """
    model.eval()
    total_loss = 0
    num_batches = 0

    with torch.no_grad():
        for batch_idx, (input_ids, target_ids) in enumerate(data_loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)

            # Forward pass
            logits = model(input_ids)

            # Calculate loss
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                target_ids.view(-1)
            )

            total_loss += loss.item()
            num_batches += 1

    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    model.train()
    return avg_loss


def train(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    num_steps=1000,
    eval_interval=100,
    save_path="model.pth"
):
    """
    Train the GPT model.

    Args:
        model: GPT model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        optimizer: Optimizer
        device: Device to train on
        num_steps: Total training steps
        eval_interval: Steps between evaluations
        save_path: Path to save the model
    """
    model.train()
    model.to(device)

    print("\n" + "=" * 70)
    print("Starting Training")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Total steps: {num_steps}")
    print(f"Evaluation interval: {eval_interval}")
    print("=" * 70 + "\n")

    # Training loop
    step = 0
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    start_time = time.time()

    # Create an iterator that cycles through the dataset
    train_iter = iter(train_loader)

    while step < num_steps:
        try:
            input_ids, target_ids = next(train_iter)
        except StopIteration:
            # Restart iterator when we reach the end
            train_iter = iter(train_loader)
            input_ids, target_ids = next(train_iter)

        input_ids = input_ids.to(device)
        target_ids = target_ids.to(device)

        # Forward pass
        logits = model(input_ids)

        # Calculate loss
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            target_ids.view(-1)
        )

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        step += 1

        # Evaluation
        if step % eval_interval == 0 or step == num_steps:
            # Calculate training and validation loss
            train_loss = calculate_loss(model, train_loader, device, max_batches=50)
            val_loss = calculate_loss(model, val_loader, device, max_batches=50)

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            # Calculate perplexity
            train_ppl = math.exp(train_loss)
            val_ppl = math.exp(val_loss)

            # Time elapsed
            elapsed = time.time() - start_time
            steps_per_sec = step / elapsed

            print(f"Step {step}/{num_steps} | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"Train PPL: {train_ppl:.2f} | "
                  f"Val PPL: {val_ppl:.2f} | "
                  f"Speed: {steps_per_sec:.2f} steps/s")

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({
                    'step': step,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'config': model.config,
                }, save_path)
                print(f"  -> Saved best model (val_loss: {val_loss:.4f})")

    total_time = time.time() - start_time
    print("\n" + "=" * 70)
    print("Training Complete!")
    print("=" * 70)
    print(f"Total time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best validation perplexity: {math.exp(best_val_loss):.2f}")
    print(f"Model saved to: {save_path}")
    print("=" * 70 + "\n")

    return train_losses, val_losses


def main():
    # Configuration
    config = {
        'data_file': 'data/raw/tourism_data.txt',
        'context_length': 256,
        'batch_size': 8,
        'learning_rate': 5e-4,
        'num_steps': 500,
        'eval_interval': 100,
        'train_split': 0.9,
        'stride': 128,
        'save_path': 'model.pth',
    }

    print("Tiny GPT Training")
    print("=" * 70)
    print("Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print("=" * 70 + "\n")

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")

    # Initialize tokenizer
    print("Initializing tokenizer...")
    tokenizer = SimpleTokenizer()
    print()

    # Create dataloaders
    print("Creating dataloaders...")
    train_loader, val_loader = create_dataloaders(
        text_file=config['data_file'],
        tokenizer=tokenizer,
        context_length=config['context_length'],
        batch_size=config['batch_size'],
        train_split=config['train_split'],
        stride=config['stride']
    )
    print()

    # Create model
    print("Creating model...")
    model = create_tiny_gpt(vocab_size=tokenizer.vocab_size)
    print()

    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        betas=(0.9, 0.95),
        weight_decay=0.1
    )

    # Train model
    train_losses, val_losses = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_steps=config['num_steps'],
        eval_interval=config['eval_interval'],
        save_path=config['save_path']
    )

    # Print final statistics
    print("Final Training Statistics:")
    print(f"  Final training loss: {train_losses[-1]:.4f}")
    print(f"  Final validation loss: {val_losses[-1]:.4f}")
    print(f"  Final training perplexity: {math.exp(train_losses[-1]):.2f}")
    print(f"  Final validation perplexity: {math.exp(val_losses[-1]):.2f}")
    print()


if __name__ == "__main__":
    # Set random seed for reproducibility
    torch.manual_seed(42)

    main()