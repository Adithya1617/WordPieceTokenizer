# WordPiece Tokenizer

A flexible, modular implementation of a WordPiece tokenizer in Python, designed for educational and portfolio purposes.

## Features

- **WordPiece tokenization algorithm** for subword tokenization
- **Customizable regex patterns** for initial tokenization
- **Special token handling** for machine learning models
- **JSON serialization** for saving and loading tokenizers
- **Pretrained tokenizer support** for loading existing tokenizers
- **Training capability** for creating custom vocabularies

## Installation

No installation required. Simply clone this repository:

```bash
git clone https://github.com/yourusername/Tokenizer.git
cd Tokenizer
```

## Dependencies

- Python 3.8+
- Standard library only (no external dependencies for core functionality)
- For visualization and advanced features (optional):
  - matplotlib
  - numpy
  - pandas
  - tqdm

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

```python
from tokenizer import WordPieceTokenizer

# Create a new tokenizer
tokenizer = WordPieceTokenizer()

# Add some tokens to the vocabulary
tokenizer.add_tokens(["hello", "world", "##s"])

# Tokenize a string
tokens = tokenizer.tokenize("hello worlds")
print(tokens)  # ['hello', 'world', '##s']

# Convert tokens to IDs
ids = tokenizer.convert_tokens_to_ids(tokens)
print(ids)  # [5, 6, 7] (actual IDs depend on vocabulary)

# Encode text directly to IDs
ids = tokenizer.encode("hello worlds")
print(ids)  # [5, 6, 7]

# Decode IDs back to text
text = tokenizer.decode(ids)
print(text)  # "hello worlds"
```

### Customizing the Tokenizer

```python
# Custom regex pattern
tokenizer = WordPieceTokenizer()
tokenizer.set_regex_pattern(r"\w+|\S")

# Custom special tokens
tokenizer.add_special_tokens({"[START]": 100, "[END]": 101})

# Configure max input characters per word
tokenizer = WordPieceTokenizer(max_input_chars_per_word=50)
```

### Saving and Loading

```python
# Save tokenizer
tokenizer.save("./my_tokenizer/")

# Load tokenizer
loaded_tokenizer = WordPieceTokenizer.load("./my_tokenizer/")

# Load pretrained tokenizer
pretrained = WordPieceTokenizer.from_pretrained("./pretrained_tokenizer/")
```

### Training a New Tokenizer

```python
# Create a new tokenizer
tokenizer = WordPieceTokenizer()

# Prepare training data
texts = ["This is a sample text", "Another example text"]

# Train the tokenizer
tokenizer.train(texts, vocab_size=1000, min_frequency=2)

# Use the trained tokenizer
tokens = tokenizer.tokenize("This is an example")
print(tokens)
```

### Training a Tokenizer for LLMs

The project includes scripts for training tokenizers specifically for Large Language Models:

```bash
# First, generate a sample corpus (optional)
python generate_sample_corpus.py --output ./sample_corpus --num-files 5

# Train a tokenizer on the corpus
python train_llm_tokenizer.py --corpus ./sample_corpus --output ./llm_tokenizer --vocab-size 5000
```

The LLM tokenizer training implements the full WordPiece algorithm which:

1. Starts with individual characters
2. Iteratively finds and merges the most frequent character/subword pairs
3. Builds a vocabulary optimized for subword tokenization
4. Adds special tokens needed for LLM tasks ([CLS], [SEP], etc.)

This approach mirrors the tokenization strategy used in models like BERT and other transformer-based LLMs.

### Training with Your Own Dataset

For custom datasets, the project includes a comprehensive preprocessing and training script:

```bash
# Preprocess and train on a directory of text files
python preprocess_and_train.py --input ./my_dataset --output ./my_tokenizer --vocab-size 10000

# Preprocess and train on a CSV file with specific text columns
python preprocess_and_train.py --input data.csv --output ./my_tokenizer --text-columns "text" "description"

# Preprocess and train on JSON files with specific text fields
python preprocess_and_train.py --input data.json --output ./my_tokenizer --text-fields "content" "title"
```

The preprocessing script supports:
- Multiple file formats (TXT, CSV, JSON, JSONL)
- Recursive directory processing
- Text cleaning options (lowercase, remove punctuation, etc.)
- Custom special tokens and vocabulary size

See `python preprocess_and_train.py --help` for all available options.

## Testing

Run the tests using:

```bash
python -m unittest tests/test_tokenizer.py
```

Or if you have pytest installed:

```bash
pytest tests/
```

## License

MIT License

## Acknowledgements

This implementation is inspired by the WordPiece tokenization algorithm used in BERT and other transformer models. It is intended for educational purposes and may not match the performance of production-grade tokenizers like those in the 🤗 Transformers library.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
