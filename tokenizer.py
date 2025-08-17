"""
WordPiece Tokenizer Implementation

This module provides a modular implementation of the WordPiece tokenization algorithm,
with support for custom regex patterns, special tokens, and JSON serialization.
"""

import re
import json
from typing import List, Dict, Set, Optional, Union, Pattern, Tuple
import os
from collections import defaultdict


class WordPieceTokenizer:
    """
    A flexible WordPiece tokenizer implementation with customizable regex patterns,
    special token handling, and serialization support.
    
    Features:
    - WordPiece tokenization (subword splitting based on vocabulary)
    - Customizable regex pattern for initial tokenization
    - Special token handling for model inputs
    - Save/load functionality for tokenizer configuration and vocabulary
    - Support for loading pretrained tokenizers
    
    Examples:
        >>> tokenizer = WordPieceTokenizer()
        >>> tokenizer.add_tokens(["hello", "world", "##s"])
        >>> tokenizer.tokenize("hello worlds")
        ['hello', 'world', '##s']
    """
    
    # Default regex pattern for initial tokenization
    # Compatible with Python's standard re module (not using \p{L} Unicode properties)
    # Matches special tokens in brackets, contractions, words, numbers, punctuation, and whitespace
    DEFAULT_REGEX = r"\[[A-Z]+\]| ?\[[A-Z]+\]|'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?\d+| ?[^\s\w\d\[\]]+|\s+(?!\S)|\s+"
    
    # Default special tokens used in many transformer models
    DEFAULT_SPECIAL_TOKENS = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "[MASK]": 4
    }
    
    def __init__(self, 
                 vocab: Optional[Dict[str, int]] = None,
                 regex_pattern: Optional[str] = None,
                 special_tokens: Optional[Dict[str, int]] = None,
                 unk_token: str = "[UNK]",
                 max_input_chars_per_word: int = 100):
        """
        Initialize a new WordPieceTokenizer.
        
        Args:
            vocab: Optional pre-existing vocabulary mapping tokens to IDs
            regex_pattern: Optional custom regex pattern for initial tokenization
            special_tokens: Optional dictionary of special tokens and their IDs
            unk_token: Token to use for unknown words (default: "[UNK]")
            max_input_chars_per_word: Maximum characters per word to attempt tokenization
                                     (longer words will become [UNK])
        """
        # Initialize vocabulary or use provided one
        self.vocab = vocab if vocab is not None else {}
        self.ids_to_tokens = {v: k for k, v in self.vocab.items()} if vocab else {}
        
        # Set up regex pattern for initial tokenization
        self.regex_pattern = regex_pattern if regex_pattern is not None else self.DEFAULT_REGEX
        self.regex_obj = re.compile(self.regex_pattern, flags=re.UNICODE)
        
        # Special tokens setup
        self.special_tokens = special_tokens if special_tokens is not None else self.DEFAULT_SPECIAL_TOKENS.copy()
        self.unk_token = unk_token
        
        # Other parameters
        self.max_input_chars_per_word = max_input_chars_per_word
        
        # Update vocab with special tokens if not already present
        self._update_vocab_with_special_tokens()

    def _update_vocab_with_special_tokens(self) -> None:
        """
        Update vocabulary with special tokens, ensuring they have assigned IDs.
        This is a private helper method.
        """
        # Get the next available ID if the vocabulary is not empty
        next_id = max(self.vocab.values()) + 1 if self.vocab else 0
        
        # Add special tokens to vocabulary if not already present
        for token, idx in self.special_tokens.items():
            if token not in self.vocab:
                # Use the specified ID for the special token
                self.vocab[token] = idx
                self.ids_to_tokens[idx] = token
                # Update next_id if necessary
                if idx >= next_id:
                    next_id = idx + 1

    def set_regex_pattern(self, pattern: str) -> None:
        """
        Set a custom regex pattern for initial tokenization.
        
        Args:
            pattern: The regex pattern string to use for initial tokenization
        """
        self.regex_pattern = pattern
        self.regex_obj = re.compile(pattern, flags=re.UNICODE)
    
    def add_special_tokens(self, tokens: Dict[str, int]) -> None:
        """
        Add new special tokens to the tokenizer.
        
        Args:
            tokens: Dictionary mapping token strings to their IDs
        """
        self.special_tokens.update(tokens)
        self._update_vocab_with_special_tokens()
    
    def add_tokens(self, tokens: List[str]) -> int:
        """
        Add new tokens to the vocabulary.
        
        Args:
            tokens: List of token strings to add
            
        Returns:
            int: Number of tokens actually added
        """
        added = 0
        # Get the next available ID
        next_id = max(self.vocab.values()) + 1 if self.vocab else 0
        
        for token in tokens:
            if token not in self.vocab:
                self.vocab[token] = next_id
                self.ids_to_tokens[next_id] = token
                next_id += 1
                added += 1
                
        return added
    
    def _tokenize_with_regex(self, text: str) -> List[str]:
        """
        Perform initial tokenization using the regex pattern.
        
        Args:
            text: Input text to tokenize
            
        Returns:
            List of token strings after initial tokenization
        """
        # Split text using the regex pattern
        tokens = self.regex_obj.findall(text)
        # Filter out empty strings
        return [token for token in tokens if token]
    
    def _wordpiece_tokenize(self, word: str) -> List[str]:
        """
        Apply WordPiece tokenization to a single word.
        
        Args:
            word: Single word to apply WordPiece tokenization to
            
        Returns:
            List of WordPiece tokens
        """
        # Skip tokenization for words that are too long
        if len(word) > self.max_input_chars_per_word:
            return [self.unk_token]
            
        # Check if the word is already in vocabulary
        if word in self.vocab:
            return [word]
            
        # Try to split the word into subwords
        tokens = []
        start = 0
        word_len = len(word)
        
        while start < word_len:
            # Try to find the longest subword starting from this position
            end = word_len
            cur_substr = None
            
            while start < end:
                substr = word[start:end]
                # Add ## prefix for continuation subwords (except at the beginning)
                if start > 0:
                    substr = "##" + substr
                    
                if substr in self.vocab:
                    cur_substr = substr
                    break
                
                end -= 1
                
            # If no subword was found, this word cannot be tokenized
            if cur_substr is None:
                return [self.unk_token]
                
            tokens.append(cur_substr)
            start = end
            
        return tokens
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize input text into subwords using WordPiece algorithm.
        
        Args:
            text: Input text to tokenize
            
        Returns:
            List of token strings
        
        Example:
            >>> tokenizer = WordPieceTokenizer()
            >>> tokenizer.add_tokens(["hello", "world", "##s"])
            >>> tokenizer.tokenize("hello worlds")
            ['hello', 'world', '##s']
        """
        # Initial tokenization using regex
        split_tokens = self._tokenize_with_regex(text)
        
        # Apply WordPiece tokenization to each token
        wordpiece_tokens = []
        for token in split_tokens:
            # Strip leading/trailing whitespace from tokens
            cleaned_token = token.strip()
            
            # Skip empty tokens
            if not cleaned_token:
                continue
                
            # Check if token is a special token
            if cleaned_token in self.special_tokens:
                wordpiece_tokens.append(cleaned_token)
                continue
                
            # Apply WordPiece tokenization
            pieces = self._wordpiece_tokenize(cleaned_token)
            wordpiece_tokens.extend(pieces)
            
        return wordpiece_tokens
    
    def convert_tokens_to_ids(self, tokens: List[str]) -> List[int]:
        """
        Convert a list of tokens to their corresponding IDs in the vocabulary.
        
        Args:
            tokens: List of token strings
            
        Returns:
            List of token IDs
            
        Example:
            >>> tokenizer = WordPieceTokenizer()
            >>> tokenizer.add_tokens(["hello", "world"])
            >>> tokenizer.convert_tokens_to_ids(["hello", "world"])
            [5, 6]  # IDs depend on the vocabulary
        """
        return [self.vocab.get(token, self.vocab.get(self.unk_token, 1)) for token in tokens]
    
    def convert_ids_to_tokens(self, ids: List[int]) -> List[str]:
        """
        Convert a list of IDs to their corresponding tokens in the vocabulary.
        
        Args:
            ids: List of token IDs
            
        Returns:
            List of token strings
        """
        return [self.ids_to_tokens.get(id, self.unk_token) for id in ids]
    
    def encode(self, text: str) -> List[int]:
        """
        Tokenize text and convert to token IDs.
        
        Args:
            text: Input text to encode
            
        Returns:
            List of token IDs
            
        Example:
            >>> tokenizer = WordPieceTokenizer()
            >>> tokenizer.add_tokens(["hello", "world"])
            >>> tokenizer.encode("hello world")
            [5, 6]  # IDs depend on the vocabulary
        """
        tokens = self.tokenize(text)
        return self.convert_tokens_to_ids(tokens)
    
    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        """
        Convert token IDs back to a string.
        
        Args:
            ids: List of token IDs to decode
            skip_special_tokens: Whether to skip special tokens in the decoding
            
        Returns:
            Decoded string
            
        Example:
            >>> tokenizer = WordPieceTokenizer()
            >>> tokenizer.add_tokens(["hello", "world"])
            >>> tokenizer.decode(tokenizer.encode("hello world"))
            'hello world'
        """
        tokens = self.convert_ids_to_tokens(ids)
        
        # Filter out special tokens if requested
        if skip_special_tokens:
            tokens = [token for token in tokens if token not in self.special_tokens]
            
        # Combine tokens into text, removing ## prefix from continuation subwords
        text = ""
        for token in tokens:
            if token.startswith("##"):
                text += token[2:]
            else:
                if text and not token.startswith("[") and not token.endswith("]"):
                    text += " "
                text += token
                
        return text.strip()
    
    def save(self, directory: str, filename: str = "tokenizer_config.json") -> None:
        """
        Save the tokenizer configuration and vocabulary to a JSON file.
        
        Args:
            directory: Directory to save the tokenizer files
            filename: Name of the configuration file (default: "tokenizer_config.json")
        """
        # Create directory if it doesn't exist
        os.makedirs(directory, exist_ok=True)
        
        # Prepare config dictionary
        config = {
            "vocab": self.vocab,
            "regex_pattern": self.regex_pattern,
            "special_tokens": self.special_tokens,
            "unk_token": self.unk_token,
            "max_input_chars_per_word": self.max_input_chars_per_word
        }
        
        # Save config to file
        config_path = os.path.join(directory, filename)
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
            
        print(f"Tokenizer saved to {config_path}")
    
    @classmethod
    def load(cls, directory: str, filename: str = "tokenizer_config.json") -> 'WordPieceTokenizer':
        """
        Load a tokenizer from a saved configuration file.
        
        Args:
            directory: Directory containing the tokenizer files
            filename: Name of the configuration file (default: "tokenizer_config.json")
            
        Returns:
            Loaded WordPieceTokenizer instance
            
        Raises:
            FileNotFoundError: If the configuration file doesn't exist
        """
        config_path = os.path.join(directory, filename)
        
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
            
        # Create new tokenizer with loaded config
        return cls(
            vocab=config.get("vocab"),
            regex_pattern=config.get("regex_pattern"),
            special_tokens=config.get("special_tokens"),
            unk_token=config.get("unk_token"),
            max_input_chars_per_word=config.get("max_input_chars_per_word")
        )
    
    @classmethod
    def from_pretrained(cls, 
                        pretrained_path: str, 
                        special_tokens: Optional[Dict[str, int]] = None) -> 'WordPieceTokenizer':
        """
        Load a pretrained tokenizer from a directory.
        
        Args:
            pretrained_path: Path to the pretrained tokenizer directory
            special_tokens: Optional dictionary of special tokens to override defaults
            
        Returns:
            WordPieceTokenizer instance initialized with the pretrained vocabulary
            
        Raises:
            FileNotFoundError: If the pretrained tokenizer files don't exist
        """
        # Try to load the tokenizer config
        tokenizer = cls.load(pretrained_path)
        
        # Override special tokens if provided
        if special_tokens:
            tokenizer.add_special_tokens(special_tokens)
            
        return tokenizer
    
    def train(self, 
              texts: List[str], 
              vocab_size: int = 30000, 
              min_frequency: int = 2,
              max_subword_length: int = 20,
              initial_alphabet: Optional[List[str]] = None) -> None:
        """
        Train a new WordPiece tokenizer on a corpus of texts using the WordPiece algorithm.
        
        This implementation follows the WordPiece algorithm as described in the BERT paper
        and similar to what's used in LLM tokenizers. It builds a vocabulary by starting
        with individual characters and iteratively adding the most frequent subword pairs.
        
        Args:
            texts: List of training texts
            vocab_size: Maximum vocabulary size (including special tokens)
            min_frequency: Minimum frequency for a token to be included
            max_subword_length: Maximum length of subwords to consider
            initial_alphabet: Optional list of characters to start with (if None, will be derived from texts)
            
        Note:
            This implementation is suitable for educational purposes but may be slow on large datasets.
            For production use, consider specialized libraries like tokenizers or SentencePiece.
        """
        print("Training a new WordPiece tokenizer using the full algorithm...")
        
        # Step 1: Tokenize texts with the basic regex pattern to get initial words
        all_words = []
        for text in texts:
            all_words.extend(self._tokenize_with_regex(text))
        
        # Step 2: Build initial alphabet (all unique characters) if not provided
        if initial_alphabet is None:
            charset = set()
            for word in all_words:
                charset.update(word)
            initial_alphabet = sorted(list(charset))
            
        # Step 3: Initialize vocabulary with special tokens and alphabet
        self.vocab = {token: idx for idx, token in enumerate(self.special_tokens.keys())}
        next_id = len(self.vocab)
        
        # Add base characters to vocabulary
        base_vocab = {char: 0 for char in initial_alphabet}
        
        # Step 4: Count word frequencies for training
        word_counts = defaultdict(int)
        for word in all_words:
            if word not in self.special_tokens:  # Don't split special tokens
                word_counts[word] += 1
        
        # Keep only words that appear at least min_frequency times
        word_counts = {w: c for w, c in word_counts.items() if c >= min_frequency}
        
        # Step 5: Prepare data for WordPiece training
        # Split words into character sequences with word counts
        def split_word_to_chars(word):
            return " ".join(list(word))
            
        # Initialize training data: words split into character sequences
        vocab = base_vocab.copy()
        split_words = {split_word_to_chars(word): count for word, count in word_counts.items()}
        
        # Step 6: Main WordPiece training loop
        # Continue adding subwords until we reach the desired vocabulary size
        # or no more valid pairs exist
        available_slots = vocab_size - len(self.special_tokens)
        
        while len(vocab) < available_slots:
            # Find all pairs of adjacent subwords and count their frequencies
            pair_counts = defaultdict(int)
            for split_word, count in split_words.items():
                symbols = split_word.split()
                for i in range(len(symbols) - 1):
                    pair = (symbols[i], symbols[i + 1])
                    if len(pair[0]) + len(pair[1]) <= max_subword_length:
                        pair_counts[pair] += count
            
            # If no more pairs, break
            if not pair_counts:
                break
                
            # Find the most frequent pair
            best_pair = max(pair_counts.items(), key=lambda x: x[1])
            
            # If below min_frequency, stop
            if best_pair[1] < min_frequency:
                break
                
            # Create new subword by merging the pair
            new_token = best_pair[0][0] + best_pair[0][1].replace("##", "")
            if len(new_token) > 1 and not new_token.startswith("##"):
                # Only initial tokens don't have ## prefix
                merge_token = new_token
            else:
                merge_token = best_pair[0][0] + best_pair[0][1]
                
            # Add to vocabulary if not already present
            if merge_token not in vocab:
                vocab[merge_token] = best_pair[1]
                
                # Update the split words with the new merged token
                new_split_words = {}
                for word, count in split_words.items():
                    new_word = word.replace(f"{best_pair[0][0]} {best_pair[0][1]}", merge_token)
                    new_split_words[new_word] = count
                split_words = new_split_words
            
            # Break if we've reached the desired vocab size
            if len(vocab) >= available_slots:
                break
                
            # Progress update every 1000 tokens
            if len(vocab) % 1000 == 0:
                print(f"Vocabulary size: {len(vocab)}")
        
        # Step 7: Convert final vocabulary to token IDs
        # Sort vocabulary by frequency for consistent IDs
        final_vocab = sorted(vocab.items(), key=lambda x: (x[1], x[0]), reverse=True)
        
        # Add tokens to the vocabulary
        for token, _ in final_vocab:
            if token not in self.vocab and len(self.vocab) < vocab_size:
                self.vocab[token] = next_id
                self.ids_to_tokens[next_id] = token
                next_id += 1
        
        # Step 8: Update the internal mappings
        self.ids_to_tokens = {v: k for k, v in self.vocab.items()}
        
        print(f"Trained WordPiece vocabulary with {len(self.vocab)} tokens")
        
        # Optional: Output some statistics about the vocabulary
        char_tokens = sum(1 for t in self.vocab if len(t) == 1)
        subword_tokens = sum(1 for t in self.vocab if t.startswith("##"))
        word_tokens = len(self.vocab) - char_tokens - subword_tokens - len(self.special_tokens)
        
        print(f"Vocabulary statistics:")
        print(f"  - Special tokens: {len(self.special_tokens)}")
        print(f"  - Character tokens: {char_tokens}")
        print(f"  - Subword tokens: {subword_tokens}")
        print(f"  - Word tokens: {word_tokens}")
