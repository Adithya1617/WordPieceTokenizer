"""
Sample script to create a small text corpus for tokenizer training.

This script generates a small corpus of text data that can be used
to train and test the WordPiece tokenizer.
"""

import os
import random
import argparse


# Sample sentences for generating a corpus
SAMPLE_SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning models require large amounts of training data.",
    "Natural language processing is a subfield of artificial intelligence.",
    "Tokenization is an essential step in text preprocessing for language models.",
    "WordPiece tokenization breaks words into subword units.",
    "Transformers have revolutionized the field of natural language understanding.",
    "Large language models are trained on vast amounts of text data.",
    "The attention mechanism allows models to focus on relevant parts of the input.",
    "Self-supervised learning reduces the need for labeled data.",
    "Transfer learning enables models to apply knowledge from one task to another.",
    "Fine-tuning adapts pretrained models to specific downstream tasks.",
    "Word embeddings represent words as dense vectors in a continuous space.",
    "Neural networks learn hierarchical representations of data.",
    "The training process optimizes model parameters to minimize loss.",
    "Generative models can create new content similar to their training data.",
    "Regularization techniques help prevent overfitting.",
    "Batch normalization stabilizes and accelerates neural network training.",
    "Dropout randomly deactivates neurons during training.",
    "Gradient descent updates weights in the direction that reduces error.",
    "Cross-validation helps assess model performance on unseen data.",
    "Hyperparameter tuning finds the optimal configuration for a model.",
    "Feature engineering transforms raw data into useful input features.",
    "Deep learning models automatically learn feature representations.",
    "Recurrent neural networks process sequential data one element at a time.",
    "Long Short-Term Memory networks help address the vanishing gradient problem.",
    "Convolutional neural networks excel at processing grid-like data such as images.",
    "Reinforcement learning trains agents through interaction with an environment.",
    "Unsupervised learning finds patterns in unlabeled data.",
    "Clustering algorithms group similar data points together.",
    "Dimensionality reduction techniques compress data while preserving important information.",
    "Attention is all you need is the title of a seminal paper in transformer architecture.",
    "The transformer architecture relies entirely on self-attention mechanisms.",
    "BERT is a bidirectional transformer pretrained on masked language modeling.",
    "GPT models are autoregressive language models based on the transformer architecture.",
    "Tokenizers split text into tokens that serve as input to language models.",
    "Byte-Pair Encoding is a subword tokenization algorithm.",
    "WordPiece tokenization is used in models like BERT and DistilBERT.",
    "SentencePiece is a tokenization library that implements subword algorithms.",
    "Vocabulary size affects the model's ability to represent rare words.",
    "Embeddings map discrete tokens to continuous vector representations.",
    "Positional encodings add information about token position to the model."
]


def generate_corpus(
    output_dir: str,
    num_files: int = 5,
    sentences_per_file: int = 100,
    repetition_factor: int = 3
) -> None:
    """
    Generate a corpus of text files for tokenizer training.
    
    Args:
        output_dir: Directory to save generated files
        num_files: Number of files to generate
        sentences_per_file: Number of sentences per file
        repetition_factor: How many times to repeat each sentence (increases frequency)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    for file_idx in range(num_files):
        file_path = os.path.join(output_dir, f"corpus_{file_idx}.txt")
        
        with open(file_path, 'w', encoding='utf-8') as f:
            for _ in range(sentences_per_file):
                # Choose a random sentence
                sentence = random.choice(SAMPLE_SENTENCES)
                
                # Repeat the sentence multiple times to increase frequency of certain words
                for _ in range(repetition_factor):
                    f.write(sentence + " ")
                
                # Add some randomness by occasionally combining sentences
                if random.random() < 0.3:
                    f.write(random.choice(SAMPLE_SENTENCES) + " ")
                
                f.write("\n")
    
    print(f"Generated {num_files} corpus files in {output_dir}")


def main():
    """Parse command line arguments and generate corpus."""
    parser = argparse.ArgumentParser(description="Generate a sample corpus for tokenizer training")
    parser.add_argument("--output", default="./sample_corpus", help="Output directory for corpus files")
    parser.add_argument("--num-files", type=int, default=5, help="Number of files to generate")
    parser.add_argument("--sentences-per-file", type=int, default=100, help="Sentences per file")
    
    args = parser.parse_args()
    
    generate_corpus(
        output_dir=args.output,
        num_files=args.num_files,
        sentences_per_file=args.sentences_per_file
    )


if __name__ == "__main__":
    main()
