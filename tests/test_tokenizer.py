"""
Test suite for the WordPiece tokenizer implementation.

This module contains comprehensive tests for the WordPieceTokenizer class,
covering basic tokenization, special token handling, serialization, and more.
"""

import unittest
import os
import json
import tempfile
import shutil
from tokenizer import WordPieceTokenizer


class TestWordPieceTokenizer(unittest.TestCase):
    """Test cases for the WordPieceTokenizer class."""
    
    def setUp(self):
        """Set up a basic tokenizer for testing."""
        self.tokenizer = WordPieceTokenizer()
        # Add some tokens to the vocabulary for testing
        self.tokenizer.add_tokens([
            "hello", "world", "##s", "test", "token", "##ize", "##r",
            "this", "is", "a", "sample", "text", "for", "word", "piece"
        ])
        
        # Create a temporary directory for save/load tests
        self.test_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up temporary files after tests."""
        shutil.rmtree(self.test_dir)
    
    def test_basic_tokenization(self):
        """Test basic tokenization functionality."""
        # Test simple word tokenization
        tokens = self.tokenizer.tokenize("hello world")
        self.assertEqual(tokens, ["hello", "world"])
        
        # Test with word that should be split with WordPiece
        tokens = self.tokenizer.tokenize("worlds")
        self.assertEqual(tokens, ["world", "##s"])
        
        # Test with unknown word
        tokens = self.tokenizer.tokenize("unknown")
        self.assertEqual(tokens, ["[UNK]"])
    
    def test_special_tokens(self):
        """Test handling of special tokens."""
        # Test tokenizing with special tokens
        tokens = self.tokenizer.tokenize("[CLS] hello world [SEP]")
        self.assertEqual(tokens, ["[CLS]", "hello", "world", "[SEP]"])
        
        # Test adding new special tokens
        self.tokenizer.add_special_tokens({"[TEST]": 100})
        tokens = self.tokenizer.tokenize("[TEST] hello")
        self.assertEqual(tokens, ["[TEST]", "hello"])
        
        # Test conversion to IDs with special tokens
        ids = self.tokenizer.convert_tokens_to_ids(["[CLS]", "hello", "[SEP]"])
        self.assertEqual(ids, [2, self.tokenizer.vocab["hello"], 3])
    
    def test_regex_pattern(self):
        """Test customization of the regex pattern."""
        # Set a simple custom pattern and test
        self.tokenizer.set_regex_pattern(r"\w+|\S")
        tokens = self.tokenizer.tokenize("hello,world")
        self.assertEqual(tokens, ["hello", ",", "world"])
    
    def test_encode_decode(self):
        """Test encoding text to IDs and decoding back to text."""
        # Test encode
        text = "hello world"
        ids = self.tokenizer.encode(text)
        self.assertEqual(ids, [self.tokenizer.vocab["hello"], self.tokenizer.vocab["world"]])
        
        # Test decode
        decoded = self.tokenizer.decode(ids)
        self.assertEqual(decoded, text)
        
        # Test with special tokens
        text = "[CLS] hello world [SEP]"
        ids = self.tokenizer.encode(text)
        decoded = self.tokenizer.decode(ids)
        self.assertEqual(decoded, text)
        
        # Test decode with skip_special_tokens
        decoded = self.tokenizer.decode(ids, skip_special_tokens=True)
        self.assertEqual(decoded, "hello world")
    
    def test_wordpiece_tokenization(self):
        """Test specific WordPiece splitting behavior."""
        # Test with a word that should be split with multiple subword tokens
        self.tokenizer.add_tokens(["token", "##ize", "##r"])
        tokens = self.tokenizer.tokenize("tokenizer")
        self.assertEqual(tokens, ["token", "##ize", "##r"])
    
    def test_save_load(self):
        """Test saving and loading tokenizer configuration."""
        # Save the tokenizer
        save_path = os.path.join(self.test_dir, "tokenizer_config.json")
        self.tokenizer.save(self.test_dir)
        self.assertTrue(os.path.exists(save_path))
        
        # Load the tokenizer
        loaded_tokenizer = WordPieceTokenizer.load(self.test_dir)
        
        # Check that the loaded tokenizer behaves like the original
        original_tokens = self.tokenizer.tokenize("hello world")
        loaded_tokens = loaded_tokenizer.tokenize("hello world")
        self.assertEqual(original_tokens, loaded_tokens)
        
        # Check vocabulary
        self.assertEqual(self.tokenizer.vocab, loaded_tokenizer.vocab)
    
    def test_from_pretrained(self):
        """Test loading a pretrained tokenizer."""
        # First save a tokenizer to simulate a pretrained one
        self.tokenizer.save(self.test_dir)
        
        # Now load it as pretrained
        pretrained = WordPieceTokenizer.from_pretrained(self.test_dir)
        
        # Test tokenization with the pretrained tokenizer
        tokens = pretrained.tokenize("hello world")
        self.assertEqual(tokens, ["hello", "world"])
        
        # Test with custom special tokens
        custom_special_tokens = {"[CUSTOM]": 101}
        pretrained_custom = WordPieceTokenizer.from_pretrained(
            self.test_dir, 
            special_tokens=custom_special_tokens
        )
        self.assertTrue("[CUSTOM]" in pretrained_custom.special_tokens)
        self.assertEqual(pretrained_custom.special_tokens["[CUSTOM]"], 101)
    
    def test_max_input_chars(self):
        """Test the max_input_chars_per_word limit."""
        # Create a tokenizer with a small max_input_chars_per_word
        small_tokenizer = WordPieceTokenizer(max_input_chars_per_word=5)
        small_tokenizer.add_tokens(["hello", "world"])
        
        # Short word should work
        tokens = small_tokenizer.tokenize("hello")
        self.assertEqual(tokens, ["hello"])
        
        # Long word should become UNK
        tokens = small_tokenizer.tokenize("helloworldthisislong")
        self.assertEqual(tokens, ["[UNK]"])

    def test_train(self):
        """Test training a new tokenizer on a corpus."""
        # Create a new tokenizer
        train_tokenizer = WordPieceTokenizer()
        
        # Sample training data
        train_texts = [
            "hello world",
            "this is a test",
            "testing the tokenizer",
            "hello again world"
        ]
        
        # Train the tokenizer
        train_tokenizer.train(train_texts, vocab_size=20, min_frequency=1)
        
        # Check that the vocabulary contains expected tokens
        common_words = ["hello", "world", "test"]
        for word in common_words:
            self.assertTrue(
                any(word == token or token.startswith("##" + word) 
                    for token in train_tokenizer.vocab.keys()),
                f"Expected token '{word}' or a subword of it not found in vocabulary"
            )
        
        # Test tokenization with the trained tokenizer
        tokens = train_tokenizer.tokenize("hello world")
        self.assertNotEqual(tokens, ["[UNK]", "[UNK]"], 
                           "Trained tokenizer failed to tokenize common words")


if __name__ == "__main__":
    unittest.main()
