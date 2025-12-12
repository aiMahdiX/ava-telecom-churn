# Contributing to Ava Telecom Churn Prediction

Thank you for your interest in contributing! This document provides guidelines for contributing to this project.

## Code of Conduct

Be respectful, inclusive, and professional in all interactions.

## Getting Started

1. **Fork the repository** on GitHub
2. **Clone your fork** locally:
   ```bash
   git clone https://github.com/aiMahdiX/ava-telecom-churn.git
   cd ava-telecom-churn
   ```

3. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   ```

4. **Install development dependencies**:
   ```bash
   pip install -r requirements.txt
   pip install -e ".[dev]"
   ```

## Development Workflow

### Creating a Feature Branch

```bash
git checkout -b feature/your-feature-name
```

Use descriptive branch names:
- `feature/add-xgboost-model`
- `fix/memory-leak-in-preprocessing`
- `docs/improve-readme`

### Code Style

We follow PEP 8 with Black formatting:

```bash
# Format code
black src/ tests/ main.py

# Check style
flake8 src/ tests/

# Sort imports
isort src/ tests/
```

### Writing Code

- Write clear, commented code
- Use type hints for function signatures
- Follow the existing code structure and patterns
- Add docstrings to all functions and classes

Example:
```python
def calculate_churn_probability(
    features: np.ndarray,
    model: object,
) -> np.ndarray:
    """
    Calculate churn probability for given features.
    
    Args:
        features: Feature matrix of shape (n_samples, n_features)
        model: Trained model with predict_proba method
        
    Returns:
        Array of churn probabilities
        
    Raises:
        ValueError: If features shape is invalid
    """
    if features.ndim != 2:
        raise ValueError(f"Expected 2D array, got {features.ndim}D")
    
    return model.predict_proba(features)[:, 1]
```

### Writing Tests

Create tests in `tests/` directory:

```python
import pytest
from src.data_loader import DataLoader

def test_dataloader_loads_files():
    """Test that DataLoader successfully loads files."""
    loader = DataLoader("test_data")
    train_df, test_df = loader.load_data()
    
    assert train_df is not None
    assert test_df is not None
    assert len(train_df) > 0
    assert len(test_df) > 0

def test_dataloader_raises_on_missing_file():
    """Test that DataLoader raises error for missing files."""
    loader = DataLoader("nonexistent")
    
    with pytest.raises(FileNotFoundError):
        loader.load_data()
```

Run tests:
```bash
pytest tests/ -v
```

### Submitting Changes

1. **Commit with clear messages**:
   ```bash
   git commit -m "Add feature: XGBoost model support"
   ```

   Good commit messages:
   - Start with a verb (Add, Fix, Update, Remove)
   - Be concise but descriptive
   - Reference issue numbers when applicable: `Fix #123`

2. **Push to your fork**:
   ```bash
   git push origin feature/your-feature-name
   ```

3. **Create a Pull Request**:
   - Provide a clear title and description
   - Reference any related issues
   - Include before/after results if applicable
   - Ensure all tests pass

## Pull Request Guidelines

### PR Title Format
```
[TYPE] Brief description

e.g., [Feature] Add support for XGBoost models
e.g., [Fix] Resolve memory leak in feature engineering
e.g., [Docs] Update installation instructions
```

### PR Description Template
```markdown
## Description
Brief description of changes.

## Type
- [ ] Feature
- [ ] Bug fix
- [ ] Documentation
- [ ] Performance improvement

## Related Issues
Fixes #123

## Changes Made
- Change 1
- Change 2
- Change 3

## Testing
- [x] Unit tests added/updated
- [x] Tests pass locally
- [x] Code follows style guidelines

## Performance Impact
Describe any performance implications.

## Screenshots/Results
If applicable, add before/after results.
```

## Reporting Issues

### Bug Reports
Include:
- Python version
- OS and version
- Steps to reproduce
- Expected behavior
- Actual behavior
- Error traceback
- Data sample (if applicable)

### Feature Requests
Include:
- Clear description of feature
- Use cases
- Proposed implementation (optional)
- Related issues/discussions

## Documentation

Help us improve documentation by:
- Fixing typos or unclear explanations
- Adding examples
- Improving docstrings
- Creating tutorials

## Performance Considerations

When proposing changes:
- Consider memory usage
- Avoid adding heavy dependencies
- Document performance implications
- Provide benchmarks for optimization changes

## Release Process

We follow Semantic Versioning:
- **MAJOR**: Breaking changes
- **MINOR**: New features (backward compatible)
- **PATCH**: Bug fixes

## Questions?

- Open a GitHub issue for questions
- Check existing issues for similar questions
- Review documentation first

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

## Recognition

We acknowledge all contributors in the project. Thank you for making this project better!

---

Thank you for contributing! 🎉
