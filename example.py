"""
Example usage of the WordPiece tokenizer.

This script demonstrates basic usage of the WordPieceTokenizer class,
including tokenization, saving/loading, and using special tokens.
"""

from tokenizer import WordPieceTokenizer


def main():
    """
    Demonstrate basic tokenizer functionality.
    """
    print("WordPiece Tokenizer Demo")
    print("-" * 30)
    
    # Create a basic tokenizer
    print("\n1. Creating a basic tokenizer")
    tokenizer = WordPieceTokenizer()
    
    # Add some words to the vocabulary
    sample_vocab = [
        "hello", "world", "##s", "token", "##ize", "##r",
        "this", "is", "a", "test", "the", "quick", "brown", "fox", 
        "jump", "##ed", "over", "lazy", "dog"
    ]
    added = tokenizer.add_tokens(sample_vocab)
    print(f"Added {added} tokens to the vocabulary")
    
    # Tokenize some text
    print("\n2. Basic tokenization examples:")
    examples = [
        "hello world",
        "hello worlds",
        "this is a test",
        "tokenizer",
        "the quick brown fox jumped over the lazy dog"
    ]
    
    for text in examples:
        tokens = tokenizer.tokenize(text)
        print(f"Text: '{text}'")
        print(f"Tokens: {tokens}")
        print(f"IDs: {tokenizer.convert_tokens_to_ids(tokens)}")
        print()
    
    # Demonstrate encode/decode
    print("\n3. Encode and decode example:")
    text = "hello worlds this is a tokenizer test"
    print(f"Original: '{text}'")
    
    # Encode to IDs
    ids = tokenizer.encode(text)
    print(f"Encoded IDs: {ids}")
    
    # Decode back to text
    decoded = tokenizer.decode(ids)
    print(f"Decoded: '{decoded}'")
    
    # Special tokens example
    print("\n4. Special tokens handling:")
    text_with_special = "[CLS] hello world [SEP]"
    tokens = tokenizer.tokenize(text_with_special)
    print(f"Text with special tokens: '{text_with_special}'")
    print(f"Tokens: {tokens}")
    
    # Encode and decode with special tokens
    ids = tokenizer.encode(text_with_special)
    print(f"With special tokens - IDs: {ids}")
    
    # Decode with and without special tokens
    decoded = tokenizer.decode(ids)
    decoded_no_special = tokenizer.decode(ids, skip_special_tokens=True)
    print(f"Decoded (with special): '{decoded}'")
    print(f"Decoded (without special): '{decoded_no_special}'")
    
    # Save and load tokenizer
    print("\n5. Saving and loading tokenizer:")
    save_dir = "./saved_tokenizer"
    tokenizer.save(save_dir)
    print(f"Tokenizer saved to {save_dir}")
    
    # Load the tokenizer
    loaded = WordPieceTokenizer.load(save_dir)
    print("Tokenizer loaded successfully")
    
    # Verify the loaded tokenizer works the same
    original_tokens = tokenizer.tokenize("hello worlds")
    loaded_tokens = loaded.tokenize("hello worlds")
    print(f"Original tokenizer result: {original_tokens}")
    print(f"Loaded tokenizer result: {loaded_tokens}")
    
    # Train a small tokenizer from scratch
    print("\n6. Training a tokenizer from scratch:")
    train_tokenizer = WordPieceTokenizer()
    
    # Simple training corpus
    corpus = [
        "hello world",
        "this is a test",
        "the quick brown fox jumped over the lazy dog",
        "tokenizer example",
        "wordpiece tokenization algorithm",
        "natural language processing",
        "machine learning models",
        "transformer based models"
    ]
    
    # Train the tokenizer
    train_tokenizer.train(corpus, vocab_size=50, min_frequency=1)
    
    # Test the trained tokenizer
    test_text = "this is a quick test of the tokenizer"
    tokens = train_tokenizer.tokenize(test_text)
    print(f"Trained tokenizer on text: '{test_text}'")
    print(f"Tokens: {tokens}")
    
    print("\nTokenizer demo completed!")


if __name__ == "__main__":
    main()
