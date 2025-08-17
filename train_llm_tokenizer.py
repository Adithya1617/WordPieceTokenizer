"""
Train a custom WordPiece tokenizer for LLMs using a sample corpus.

This script demonstrates how to train a custom WordPiece tokenizer
on a dataset and save it for later use in language models.
"""

import os
import argparse
from typing import List, Optional
from tokenizer import WordPieceTokenizer


def read_text_files(directory: str) -> List[str]:
    """
    Read all text files from a directory.
    
    Args:
        directory: Path to directory containing text files
        
    Returns:
        List of text strings from all files
    """
    texts = []
    for filename in os.listdir(directory):
        if filename.endswith('.txt'):
            file_path = os.path.join(directory, filename)
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    texts.append(f.read())
            except Exception as e:
                print(f"Error reading {file_path}: {e}")
    return texts


def train_tokenizer(
    corpus_path: str,
    output_dir: str,
    vocab_size: int = 10000,
    min_frequency: int = 2,
    max_subword_length: int = 20
) -> None:
    """
    Train a WordPiece tokenizer on a corpus of text files.
    
    Args:
        corpus_path: Path to directory containing text files for training
        output_dir: Directory to save the trained tokenizer
        vocab_size: Maximum vocabulary size
        min_frequency: Minimum frequency for a token to be included
        max_subword_length: Maximum length of subwords to consider
    """
    print(f"Reading corpus from {corpus_path}...")
    
    # Read training data
    if os.path.isdir(corpus_path):
        texts = read_text_files(corpus_path)
    else:
        # Single file
        with open(corpus_path, 'r', encoding='utf-8') as f:
            texts = [f.read()]
    
    print(f"Read {len(texts)} text documents with a total of {sum(len(t) for t in texts)} characters")
    
    # Create a new tokenizer
    tokenizer = WordPieceTokenizer()
    
    # Define custom special tokens for LLMs
    special_tokens = {
        "[PAD]": 0,      # Padding token
        "[UNK]": 1,      # Unknown token
        "[CLS]": 2,      # Classification token (start of sequence)
        "[SEP]": 3,      # Separator token
        "[MASK]": 4,     # Mask token for masked language modeling
        "[BOS]": 5,      # Beginning of sequence
        "[EOS]": 6       # End of sequence
    }
    
    # Set custom special tokens
    tokenizer.special_tokens = special_tokens
    tokenizer._update_vocab_with_special_tokens()
    
    # Train the tokenizer
    print("Training tokenizer...")
    tokenizer.train(
        texts=texts,
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        max_subword_length=max_subword_length
    )
    
    # Save the trained tokenizer
    os.makedirs(output_dir, exist_ok=True)
    tokenizer.save(output_dir)
    print(f"Tokenizer saved to {output_dir}")
    
    # Test the tokenizer on a sample text
    sample_text = "Hello world! This is a test of our new WordPiece tokenizer for language models."
    tokens = tokenizer.tokenize(sample_text)
    print("\nSample tokenization:")
    print(f"Text: {sample_text}")
    print(f"Tokens: {tokens}")
    print(f"IDs: {tokenizer.convert_tokens_to_ids(tokens)}")
    
    # Show how to encode a typical LLM input with special tokens
    lm_input = "[CLS] Hello world! [SEP] This is a test. [SEP]"
    tokens = tokenizer.tokenize(lm_input)
    ids = tokenizer.convert_tokens_to_ids(tokens)
    print("\nLLM input example:")
    print(f"Input: {lm_input}")
    print(f"Tokens: {tokens}")
    print(f"IDs: {ids}")


def main():
    """Parse command line arguments and run tokenizer training."""
    parser = argparse.ArgumentParser(description="Train a WordPiece tokenizer for LLMs")
    parser.add_argument("--corpus", required=True, help="Path to corpus file or directory")
    parser.add_argument("--output", default="./trained_tokenizer", help="Output directory for trained tokenizer")
    parser.add_argument("--vocab-size", type=int, default=10000, help="Vocabulary size (default: 10000)")
    parser.add_argument("--min-frequency", type=int, default=2, help="Minimum token frequency (default: 2)")
    parser.add_argument("--max-subword-length", type=int, default=20, help="Maximum subword length (default: 20)")
    
    args = parser.parse_args()
    
    train_tokenizer(
        corpus_path=args.corpus,
        output_dir=args.output,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        max_subword_length=args.max_subword_length
    )


if __name__ == "__main__":
    main()
