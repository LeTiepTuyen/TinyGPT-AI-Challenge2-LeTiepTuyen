"""
Interactive Chat with Trained Tiny GPT Model

This script provides an interactive demo for:
- Generating tourism-related text
- Evaluating generation quality with perplexity
- Professional chatbot-style interface
"""

import torch
import torch.nn.functional as F
import math
from model import GPTModel
from tokenizer import SimpleTokenizer


def load_trained_model(model_path='model.pth'):
    """
    Load the trained GPT model from checkpoint.

    Args:
        model_path: Path to the model checkpoint

    Returns:
        model: Loaded GPT model
        tokenizer: Tokenizer instance
        config: Model configuration
    """
    print("Loading trained model...")

    # Initialize tokenizer
    tokenizer = SimpleTokenizer()

    # Load checkpoint
    checkpoint = torch.load(model_path, map_location='cpu')
    config = checkpoint['config']

    # Create model
    model = GPTModel(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"Model loaded successfully!")
    print(f"  Training loss: {checkpoint['train_loss']:.4f}")
    print(f"  Validation loss: {checkpoint['val_loss']:.4f}")
    print(f"  Training step: {checkpoint['step']}")
    print()

    return model, tokenizer, config


def calculate_perplexity(model, tokenizer, text):
    """
    Calculate perplexity of a given text sequence.

    Perplexity measures how well the model predicts the text.
    Lower perplexity = better prediction.

    Args:
        model: GPT model
        tokenizer: Tokenizer instance
        text: Text to evaluate

    Returns:
        loss: Cross-entropy loss
        perplexity: Perplexity score (exp(loss))
    """
    model.eval()

    # Encode text
    token_ids = tokenizer.encode(text)

    if len(token_ids) < 2:
        return 0.0, 1.0

    # Convert to tensor
    input_ids = torch.tensor(token_ids[:-1]).unsqueeze(0)  # All but last token
    target_ids = torch.tensor(token_ids[1:]).unsqueeze(0)  # All but first token

    # Forward pass
    with torch.no_grad():
        logits = model(input_ids)

        # Calculate loss
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            target_ids.view(-1)
        )

    # Calculate perplexity
    perplexity = math.exp(loss.item())

    return loss.item(), perplexity


def generate_text(model, tokenizer, prompt, max_new_tokens=75, temperature=0.8, top_k=50):
    """
    Generate text from a prompt using the trained model.

    Args:
        model: GPT model
        tokenizer: Tokenizer instance
        prompt: Starting text
        max_new_tokens: Number of tokens to generate
        temperature: Sampling temperature (higher = more random)
        top_k: Top-k sampling parameter

    Returns:
        generated_text: Complete generated text (prompt + new text)
    """
    model.eval()

    # Encode prompt
    token_ids = tokenizer.encode(prompt)

    if len(token_ids) == 0:
        token_ids = [0]  # Start token if prompt is empty

    # Convert to tensor
    idx = torch.tensor(token_ids).unsqueeze(0)

    # Generate
    with torch.no_grad():
        generated_ids = model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k
        )

    # Decode
    generated_text = tokenizer.decode(generated_ids[0])

    return generated_text


def print_header():
    """Print a professional header for the chat interface."""
    print("\n" + "=" * 80)
    print("         TINY GPT - TOURISM TEXT GENERATOR - INTERACTIVE DEMO")
    print("=" * 80)
    print()
    print("  Welcome! This AI model has been trained on tourism-related text.")
    print("  It can generate travel descriptions, destination information, and more.")
    print()
    print("  Commands:")
    print("    - Enter a prompt to generate text")
    print("    - Type 'q' or 'Q' to quit")
    print("    - Type 'help' for generation tips")
    print()
    print("=" * 80)
    print()


def print_help():
    """Print helpful tips for using the generator."""
    print("\n" + "-" * 80)
    print("GENERATION TIPS:")
    print("-" * 80)
    print()
    print("  Try prompts like:")
    print("    • 'Paris is known for'")
    print("    • 'The best time to visit Tokyo'")
    print("    • 'Welcome to Barcelona,'")
    print("    • 'Travelers enjoy visiting'")
    print("    • 'The Sydney Opera House'")
    print()
    print("  The model works best with:")
    print("    ✓ Tourism-related topics (cities, attractions, travel)")
    print("    ✓ Clear, complete sentence starters")
    print("    ✓ Descriptive beginnings")
    print()
    print("-" * 80)
    print()


def interactive_chat():
    """
    Main interactive chat loop.
    """
    # Print header
    print_header()

    # Load model
    try:
        model, tokenizer, config = load_trained_model('model.pth')
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Please ensure 'model.pth' exists and training was completed.")
        return

    # Generation parameters
    max_tokens = 75
    temperature = 0.8
    top_k = 50

    print(f"Generation Settings:")
    print(f"  • Max tokens: {max_tokens}")
    print(f"  • Temperature: {temperature}")
    print(f"  • Top-k sampling: {top_k}")
    print()
    print("=" * 80)
    print()

    # Chat loop
    generation_count = 0

    while True:
        # Get user input
        try:
            user_input = input(">> Enter your prompt (or 'q' to quit): ").strip()
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break

        # Check for quit command
        if user_input.lower() in ['q', 'quit', 'exit']:
            print("\n" + "=" * 80)
            print(f"Session completed! Generated {generation_count} responses.")
            print("Thank you for using Tiny GPT Tourism Generator!")
            print("=" * 80 + "\n")
            break

        # Check for help command
        if user_input.lower() == 'help':
            print_help()
            continue

        # Check for empty input
        if not user_input:
            print("! Please enter a prompt.\n")
            continue

        # Generate text
        print()
        print("-" * 80)
        print("GENERATING...")
        print("-" * 80)

        try:
            generated_text = generate_text(
                model=model,
                tokenizer=tokenizer,
                prompt=user_input,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k
            )

            # Display generated text
            print()
            print("AI Response:")
            print("-" * 80)
            print(generated_text)
            print("-" * 80)

            # Calculate perplexity for the generated text
            loss, perplexity = calculate_perplexity(model, tokenizer, generated_text)

            # Display evaluation metrics
            print()
            print(">> Evaluation Metrics:")
            print(f"   - Loss: {loss:.4f}")
            print(f"   - Perplexity: {perplexity:.2f}")
            print()

            generation_count += 1

        except Exception as e:
            print(f"\n!  Error during generation: {e}\n")
            continue

        print("=" * 80)
        print()


def main():
    """Entry point for the interactive chat."""
    interactive_chat()


if __name__ == "__main__":
    main()