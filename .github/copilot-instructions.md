# Copilot Instructions for Tokenizer Project

## Project Overview
This repository is for building a custom tokenizer. The goal is to create a modular, well-documented tokenizer implementation that can be easily extended and tested. The project is intended for educational and portfolio purposes.

## Architecture & Structure
- Place main source code in the root directory or a `src/` folder.
- Keep tests in a `tests/` directory.
- Add a `README.md` with usage instructions and examples.
- Use a single entry point (e.g., `tokenizer.py`) for the main tokenizer logic.

## Developer Workflows
- Use Python 3.8+ for development.
- To run the tokenizer: `python tokenizer.py`
- To run tests (if using pytest): `pytest tests/`
- Document new features and usage in `README.md`.

## Patterns & Conventions

## Scalability & Code Standards
- Structure code modularly: separate core logic, utilities, and tests.
- Implement the tokenizer as a class with clear, extensible methods (e.g., `tokenize`, `add_rule`).
- Use type hints for all function signatures.
- Document all public classes/functions with docstrings and sample input/output.
- Place main code in `tokenizer.py`, tests in `tests/test_tokenizer.py`.
- Follow PEP8 for code style and naming conventions.
- Make features (e.g., regex rules, custom token types) extensible via configuration or subclassing.
- Update `README.md` with usage, examples, and any external dependencies.

- If using external libraries (e.g., `re` for regex), document them in `README.md`.

## Example File Structure
```
Tokenizer/
├── tokenizer.py
├── tests/
│   └── test_tokenizer.py
├── README.md
└── .github/
    └── copilot-instructions.md
```

## Getting Started
- Implement a basic tokenizer in `tokenizer.py`.
- Add tests in `tests/test_tokenizer.py`.
- Update `README.md` with examples and instructions.

---

If you add new components or workflows, update this file to help future AI agents and developers be productive quickly.
