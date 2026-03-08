# Contributing Guide

Thank you for your interest in contributing to this project! This document provides guidelines and instructions for contributing.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [How to Contribute](#how-to-contribute)
- [Code Style](#code-style)
- [Testing](#testing)
- [Pull Request Process](#pull-request-process)

## Code of Conduct

Be respectful and inclusive. We welcome contributions from everyone regardless of experience level, background, or identity.

## Getting Started

1. Fork the repository
2. Clone your fork locally:
   ```bash
   git clone https://github.com/YOUR_USERNAME/CA_Resnet_50_Research.git
   cd CA_Resnet_50_Research
   ```
3. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

## Development Setup

1. Install development dependencies:
   ```bash
   pip install -r requirements.txt
   pip install pytest flake8  # Additional dev tools
   ```

2. Download the TrashNet dataset:
   - Visit: https://github.com/garythung/trashnet
   - Extract to `dataset-resized/` in the project root

3. Verify setup:
   ```bash
   pytest tests/ -v
   ```

## How to Contribute

### Reporting Bugs

1. Check existing issues to avoid duplicates
2. Open a new issue with:
   - Clear title and description
   - Steps to reproduce
   - Expected vs actual behavior
   - System info (Python version, PyTorch version, OS)

### Suggesting Enhancements

1. Open an issue with the "enhancement" label
2. Describe the feature and its benefits
3. Provide examples if possible

### Contributing Code

1. Create a feature branch:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Make your changes following the code style guidelines

3. Add tests for new functionality

4. Ensure all tests pass:
   ```bash
   pytest tests/ -v
   ```

5. Commit with clear messages:
   ```bash
   git commit -m "Add: Description of your changes"
   ```

## Code Style

- Follow PEP 8 guidelines
- Use meaningful variable names
- Add docstrings to functions and classes
- Keep functions focused and concise

### Code Formatting

```bash
# Check code style
flake8 CA注意力机制在Resnet_50的优势研究/ tests/

# Or use auto-formatter
pip install black
black CA注意力机制在Resnet_50的优势研究/ tests/
```

### Docstring Format

```python
def function_name(param1, param2):
    """Brief description of function.
    
    Args:
        param1 (type): Description of param1.
        param2 (type): Description of param2.
    
    Returns:
        type: Description of return value.
    
    Example:
        >>> result = function_name(1, 2)
        >>> print(result)
    """
    pass
```

## Testing

### Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=. --cov-report=html
```

### Writing Tests

- Place tests in `tests/` directory
- Name test files as `test_*.py`
- Use descriptive test method names

```python
class TestYourFeature(unittest.TestCase):
    def test_specific_behavior(self):
        # Arrange
        input_data = create_test_data()
        expected = expected_output()
        
        # Act
        result = your_function(input_data)
        
        # Assert
        self.assertEqual(result, expected)
```

## Pull Request Process

1. Update documentation if needed
2. Add tests for new features
3. Ensure CI passes (if configured)
4. Request review from maintainers
5. Address review feedback

### PR Checklist

- [ ] Code follows project style guidelines
- [ ] Documentation updated
- [ ] Tests added/updated and passing
- [ ] Commit messages are clear
- [ ] PR description explains changes

## Questions?

Open an issue with the "question" label or reach out to the maintainers.

Thank you for contributing!
