"""
Preprocess dataset and train WordPiece tokenizer.

This script handles dataset preprocessing from various formats
(CSV, JSON, TXT, JSONL) and trains a WordPiece tokenizer
for use in language models.
"""

import os
import re
import json
import csv
import argparse
import logging
from typing import List, Dict, Any, Optional, Union
import glob
from tqdm import tqdm
import pandas as pd
from tokenizer import WordPieceTokenizer


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


class DatasetPreprocessor:
    """
    Preprocesses text datasets in various formats for tokenizer training.
    
    Features:
    - Supports CSV, JSON, TXT, and JSONL formats
    - Text cleaning options (lowercase, remove punctuation, etc.)
    - Handles multiple text columns in structured data
    - Supports recursive directory processing
    """
    
    def __init__(
        self,
        lowercase: bool = True,
        remove_punctuation: bool = False,
        remove_numbers: bool = False,
        remove_extra_whitespace: bool = True,
        min_line_length: int = 10
    ):
        """
        Initialize the dataset preprocessor with cleaning options.
        
        Args:
            lowercase: Convert text to lowercase
            remove_punctuation: Remove punctuation marks
            remove_numbers: Remove numerical digits
            remove_extra_whitespace: Normalize whitespace
            min_line_length: Minimum character length to keep a line
        """
        self.lowercase = lowercase
        self.remove_punctuation = remove_punctuation
        self.remove_numbers = remove_numbers
        self.remove_extra_whitespace = remove_extra_whitespace
        self.min_line_length = min_line_length
        
        # Compile regex patterns for text cleaning
        self.punctuation_pattern = re.compile(r'[^\w\s]')
        self.numbers_pattern = re.compile(r'\d+')
        self.whitespace_pattern = re.compile(r'\s+')
    
    def clean_text(self, text: str) -> str:
        """
        Clean text according to preprocessing options.
        
        Args:
            text: Raw text string
            
        Returns:
            Cleaned text string
        """
        if not text or not isinstance(text, str):
            return ""
            
        # Apply cleaning options
        if self.lowercase:
            text = text.lower()
            
        if self.remove_punctuation:
            text = self.punctuation_pattern.sub(' ', text)
            
        if self.remove_numbers:
            text = self.numbers_pattern.sub(' ', text)
            
        if self.remove_extra_whitespace:
            text = self.whitespace_pattern.sub(' ', text)
            text = text.strip()
            
        return text
    
    def process_text_file(self, file_path: str) -> List[str]:
        """
        Process a plain text file.
        
        Args:
            file_path: Path to text file
            
        Returns:
            List of cleaned text lines
        """
        logger.info(f"Processing text file: {file_path}")
        texts = []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    clean_line = self.clean_text(line)
                    if len(clean_line) >= self.min_line_length:
                        texts.append(clean_line)
        except UnicodeDecodeError:
            # Try with different encoding if UTF-8 fails
            try:
                with open(file_path, 'r', encoding='latin-1') as f:
                    for line in f:
                        clean_line = self.clean_text(line)
                        if len(clean_line) >= self.min_line_length:
                            texts.append(clean_line)
                logger.warning(f"Processed {file_path} with latin-1 encoding")
            except Exception as e:
                logger.error(f"Failed to process {file_path}: {e}")
        except Exception as e:
            logger.error(f"Failed to process {file_path}: {e}")
            
        return texts
    
    def process_csv_file(
        self, 
        file_path: str, 
        text_columns: Optional[List[str]] = None,
        delimiter: str = ','
    ) -> List[str]:
        """
        Process a CSV file, extracting and cleaning text from specified columns.
        
        Args:
            file_path: Path to CSV file
            text_columns: Names or indices of columns containing text (None = all columns)
            delimiter: CSV delimiter character
            
        Returns:
            List of cleaned text strings
        """
        logger.info(f"Processing CSV file: {file_path}")
        texts = []
        
        try:
            # Use pandas for more robust CSV handling
            df = pd.read_csv(file_path, delimiter=delimiter, error_bad_lines=False)
            
            # If text_columns not specified, use all string columns
            if text_columns is None:
                text_columns = df.select_dtypes(include='object').columns.tolist()
            
            # Handle numeric column indices
            columns_to_use = []
            for col in text_columns:
                if isinstance(col, int):
                    if col < len(df.columns):
                        columns_to_use.append(df.columns[col])
                else:
                    if col in df.columns:
                        columns_to_use.append(col)
            
            # Process each row
            for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing CSV rows"):
                row_texts = []
                for col in columns_to_use:
                    if pd.notna(row[col]):
                        clean_text = self.clean_text(str(row[col]))
                        if len(clean_text) >= self.min_line_length:
                            row_texts.append(clean_text)
                
                if row_texts:
                    texts.extend(row_texts)
                    
        except Exception as e:
            logger.error(f"Failed to process CSV {file_path}: {e}")
            
        return texts
    
    def process_json_file(
        self, 
        file_path: str, 
        text_fields: Optional[List[str]] = None
    ) -> List[str]:
        """
        Process a JSON file, extracting text from specified fields.
        
        Args:
            file_path: Path to JSON file
            text_fields: Names of fields containing text (None = all string fields)
            
        Returns:
            List of cleaned text strings
        """
        logger.info(f"Processing JSON file: {file_path}")
        texts = []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            # Extract texts recursively
            extracted = self._extract_texts_from_json(data, text_fields)
            texts.extend([t for t in extracted if len(t) >= self.min_line_length])
                
        except UnicodeDecodeError:
            # Try with different encoding
            try:
                with open(file_path, 'r', encoding='latin-1') as f:
                    data = json.load(f)
                
                extracted = self._extract_texts_from_json(data, text_fields)
                texts.extend([t for t in extracted if len(t) >= self.min_line_length])
                logger.warning(f"Processed {file_path} with latin-1 encoding")
            except Exception as e:
                logger.error(f"Failed to process {file_path}: {e}")
        except Exception as e:
            logger.error(f"Failed to process JSON {file_path}: {e}")
            
        return texts
    
    def process_jsonl_file(
        self, 
        file_path: str, 
        text_fields: Optional[List[str]] = None
    ) -> List[str]:
        """
        Process a JSONL file (JSON Lines), extracting text from specified fields.
        
        Args:
            file_path: Path to JSONL file
            text_fields: Names of fields containing text (None = all string fields)
            
        Returns:
            List of cleaned text strings
        """
        logger.info(f"Processing JSONL file: {file_path}")
        texts = []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in tqdm(f, desc="Processing JSONL lines"):
                    try:
                        data = json.loads(line.strip())
                        extracted = self._extract_texts_from_json(data, text_fields)
                        texts.extend([t for t in extracted if len(t) >= self.min_line_length])
                    except json.JSONDecodeError:
                        continue
                        
        except UnicodeDecodeError:
            # Try with different encoding
            try:
                with open(file_path, 'r', encoding='latin-1') as f:
                    for line in f:
                        try:
                            data = json.loads(line.strip())
                            extracted = self._extract_texts_from_json(data, text_fields)
                            texts.extend([t for t in extracted if len(t) >= self.min_line_length])
                        except json.JSONDecodeError:
                            continue
                logger.warning(f"Processed {file_path} with latin-1 encoding")
            except Exception as e:
                logger.error(f"Failed to process {file_path}: {e}")
        except Exception as e:
            logger.error(f"Failed to process JSONL {file_path}: {e}")
            
        return texts
    
    def _extract_texts_from_json(
        self, 
        data: Any, 
        text_fields: Optional[List[str]] = None
    ) -> List[str]:
        """
        Recursively extract text from a JSON object.
        
        Args:
            data: JSON data (dict, list, or primitive)
            text_fields: Field names to extract (None = all string fields)
            
        Returns:
            List of cleaned text strings
        """
        texts = []
        
        if isinstance(data, dict):
            for key, value in data.items():
                if text_fields is None or key in text_fields:
                    if isinstance(value, str):
                        clean_text = self.clean_text(value)
                        if clean_text:
                            texts.append(clean_text)
                    elif isinstance(value, (dict, list)):
                        texts.extend(self._extract_texts_from_json(value, text_fields))
                elif isinstance(value, (dict, list)):
                    texts.extend(self._extract_texts_from_json(value, text_fields))
        
        elif isinstance(data, list):
            for item in data:
                texts.extend(self._extract_texts_from_json(item, text_fields))
                
        return texts
    
    def process_file(
        self, 
        file_path: str,
        text_columns: Optional[List[Union[str, int]]] = None,
        text_fields: Optional[List[str]] = None,
        csv_delimiter: str = ','
    ) -> List[str]:
        """
        Process a single file based on its extension.
        
        Args:
            file_path: Path to the file
            text_columns: Column names/indices for CSV files
            text_fields: Field names for JSON/JSONL files
            csv_delimiter: Delimiter for CSV files
            
        Returns:
            List of cleaned text strings
        """
        file_ext = os.path.splitext(file_path)[1].lower()
        
        if file_ext == '.txt':
            return self.process_text_file(file_path)
        elif file_ext == '.csv':
            return self.process_csv_file(file_path, text_columns, csv_delimiter)
        elif file_ext == '.json':
            return self.process_json_file(file_path, text_fields)
        elif file_ext in ['.jsonl', '.jl']:
            return self.process_jsonl_file(file_path, text_fields)
        else:
            logger.warning(f"Unsupported file format: {file_ext}")
            return []
    
    def process_directory(
        self, 
        directory: str,
        recursive: bool = True,
        file_extensions: Optional[List[str]] = None,
        text_columns: Optional[List[Union[str, int]]] = None,
        text_fields: Optional[List[str]] = None,
        csv_delimiter: str = ','
    ) -> List[str]:
        """
        Process all supported files in a directory.
        
        Args:
            directory: Path to the directory
            recursive: Whether to process subdirectories recursively
            file_extensions: File extensions to process (None = all supported)
            text_columns: Column names/indices for CSV files
            text_fields: Field names for JSON/JSONL files
            csv_delimiter: Delimiter for CSV files
            
        Returns:
            List of cleaned text strings
        """
        logger.info(f"Processing directory: {directory}")
        all_texts = []
        
        if file_extensions is None:
            file_extensions = ['.txt', '.csv', '.json', '.jsonl', '.jl']
            
        # Normalize extensions to include the dot
        file_extensions = [ext if ext.startswith('.') else f'.{ext}' for ext in file_extensions]
        
        # Get all matching files
        if recursive:
            pattern = os.path.join(directory, '**', '*')
            file_paths = [f for f in glob.glob(pattern, recursive=True) if os.path.isfile(f)]
        else:
            pattern = os.path.join(directory, '*')
            file_paths = [f for f in glob.glob(pattern) if os.path.isfile(f)]
            
        # Filter by extension
        file_paths = [f for f in file_paths if os.path.splitext(f)[1].lower() in file_extensions]
        
        # Process each file
        for file_path in tqdm(file_paths, desc="Processing files"):
            texts = self.process_file(
                file_path,
                text_columns=text_columns,
                text_fields=text_fields,
                csv_delimiter=csv_delimiter
            )
            all_texts.extend(texts)
            
        return all_texts


def train_tokenizer_from_processed_data(
    texts: List[str],
    output_dir: str,
    vocab_size: int = 30000,
    min_frequency: int = 2,
    max_subword_length: int = 20,
    special_tokens: Optional[Dict[str, int]] = None
) -> None:
    """
    Train a WordPiece tokenizer on preprocessed texts.
    
    Args:
        texts: List of preprocessed text strings
        output_dir: Directory to save the trained tokenizer
        vocab_size: Maximum vocabulary size
        min_frequency: Minimum frequency for token inclusion
        max_subword_length: Maximum length of subwords
        special_tokens: Custom special tokens and their IDs
    """
    logger.info(f"Training tokenizer with {len(texts)} texts")
    logger.info(f"Total text size: {sum(len(t) for t in texts)} characters")
    
    # Set default special tokens for LLMs if not provided
    if special_tokens is None:
        special_tokens = {
            "[PAD]": 0,
            "[UNK]": 1,
            "[CLS]": 2,
            "[SEP]": 3,
            "[MASK]": 4,
            "[BOS]": 5,
            "[EOS]": 6
        }
    
    # Create and train tokenizer
    tokenizer = WordPieceTokenizer()
    tokenizer.special_tokens = special_tokens
    tokenizer._update_vocab_with_special_tokens()
    
    # Train the tokenizer
    tokenizer.train(
        texts=texts,
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        max_subword_length=max_subword_length
    )
    
    # Save the trained tokenizer
    os.makedirs(output_dir, exist_ok=True)
    tokenizer.save(output_dir)
    logger.info(f"Tokenizer saved to {output_dir}")
    
    # Test the tokenizer on a sample text
    if texts:
        sample_text = texts[0][:100] if len(texts[0]) > 100 else texts[0]
        tokens = tokenizer.tokenize(sample_text)
        logger.info("\nSample tokenization:")
        logger.info(f"Text: {sample_text}")
        logger.info(f"Tokens: {tokens}")
        logger.info(f"IDs: {tokenizer.convert_tokens_to_ids(tokens)}")


def main():
    """Parse command line arguments and run preprocessing and training."""
    parser = argparse.ArgumentParser(
        description="Preprocess dataset and train WordPiece tokenizer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Input arguments
    parser.add_argument("--input", required=True, 
                        help="Path to input file or directory")
    parser.add_argument("--output", default="./trained_tokenizer",
                        help="Output directory for trained tokenizer")
    parser.add_argument("--recursive", action="store_true", 
                        help="Process subdirectories recursively")
    parser.add_argument("--file-extensions", nargs="+", 
                        default=[".txt", ".csv", ".json", ".jsonl", ".jl"],
                        help="File extensions to process")
    
    # Format-specific arguments
    parser.add_argument("--text-columns", nargs="+", 
                        help="Column names/indices for CSV files")
    parser.add_argument("--text-fields", nargs="+", 
                        help="Field names for JSON/JSONL files")
    parser.add_argument("--csv-delimiter", default=",",
                        help="Delimiter for CSV files")
    
    # Preprocessing arguments
    parser.add_argument("--no-lowercase", action="store_true",
                        help="Don't convert text to lowercase")
    parser.add_argument("--remove-punctuation", action="store_true",
                        help="Remove punctuation from text")
    parser.add_argument("--remove-numbers", action="store_true",
                        help="Remove numbers from text")
    parser.add_argument("--keep-whitespace", action="store_true",
                        help="Don't normalize whitespace")
    parser.add_argument("--min-line-length", type=int, default=10,
                        help="Minimum character length to keep a line")
    
    # Tokenizer training arguments
    parser.add_argument("--vocab-size", type=int, default=30000,
                        help="Vocabulary size")
    parser.add_argument("--min-frequency", type=int, default=2,
                        help="Minimum token frequency")
    parser.add_argument("--max-subword-length", type=int, default=20,
                        help="Maximum subword length")
    
    # Parse arguments
    args = parser.parse_args()
    
    # Convert column indices from strings to integers if needed
    text_columns = args.text_columns
    if text_columns:
        text_columns = [int(col) if col.isdigit() else col for col in text_columns]
    
    # Create preprocessor
    preprocessor = DatasetPreprocessor(
        lowercase=not args.no_lowercase,
        remove_punctuation=args.remove_punctuation,
        remove_numbers=args.remove_numbers,
        remove_extra_whitespace=not args.keep_whitespace,
        min_line_length=args.min_line_length
    )
    
    # Process input
    texts = []
    input_path = args.input
    
    if os.path.isdir(input_path):
        texts = preprocessor.process_directory(
            directory=input_path,
            recursive=args.recursive,
            file_extensions=args.file_extensions,
            text_columns=text_columns,
            text_fields=args.text_fields,
            csv_delimiter=args.csv_delimiter
        )
    else:
        texts = preprocessor.process_file(
            file_path=input_path,
            text_columns=text_columns,
            text_fields=args.text_fields,
            csv_delimiter=args.csv_delimiter
        )
    
    # Check if we have enough data
    if not texts:
        logger.error("No text data was extracted. Check your input files and parameters.")
        return
    
    logger.info(f"Extracted {len(texts)} text segments")
    
    # Save preprocessed data sample for reference
    sample_path = os.path.join(os.path.dirname(args.output), "preprocessed_sample.txt")
    with open(sample_path, "w", encoding="utf-8") as f:
        for i, text in enumerate(texts[:100]):  # Save first 100 texts as sample
            f.write(f"TEXT {i}:\n{text}\n\n")
    logger.info(f"Saved preprocessed sample to {sample_path}")
    
    # Train tokenizer
    train_tokenizer_from_processed_data(
        texts=texts,
        output_dir=args.output,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        max_subword_length=args.max_subword_length
    )


if __name__ == "__main__":
    main()
