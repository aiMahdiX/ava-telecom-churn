# Installation and Development Guide

## System Requirements

- **Python**: 3.8 or higher
- **OS**: Linux, macOS, or Windows
- **RAM**: Minimum 4GB (8GB recommended)
- **Disk**: Minimum 2GB free space

## Installation Methods

### Method 1: Using pip with requirements.txt (Recommended)

```bash
# Clone the repository
git clone https://github.com/aiMahdiX/ava-telecom-churn.git
cd ava-telecom-churn

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Linux/macOS:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Method 2: Using pip with setup.py

```bash
# Clone repository
git clone https://github.com/aiMahdiX/ava-telecom-churn.git
cd ava-telecom-churn

# Create virtual environment
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Install in development mode
pip install -e .

# Install dev dependencies
pip install -e ".[dev]"
```

### Method 3: Using Docker

```bash
# Build Docker image
docker build -t ava-telecom-churn .

# Run container
docker run -v $(pwd)/data:/app/data -v $(pwd)/output:/app/output ava-telecom-churn
```

## Verification

Verify installation:

```bash
python -c "import pandas, sklearn, lightgbm; print('All imports successful')"
```

## Development Setup

### 1. Install Development Dependencies

```bash
pip install -r requirements.txt
pip install -e ".[dev]"
```

### 2. Code Formatting

```bash
# Format code with Black
black src/ tests/ main.py

# Sort imports with isort
isort src/ tests/ main.py

# Check code style with flake8
flake8 src/ tests/ main.py --max-line-length=99
```

### 3. Type Checking

```bash
mypy src/
```

### 4. Run Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_data_loader.py -v

# Run specific test
pytest tests/test_data_loader.py::TestDataLoader::test_load_data_success -v
```

## Troubleshooting

### ImportError for LightGBM

If you see an error about LightGBM compilation:

```bash
# Try installing with conda instead
conda install lightgbm

# Or install from source
pip install lightgbm --no-binary lightgbm
```

### Permission Denied (Linux/macOS)

```bash
# Make scripts executable
chmod +x *.py
```

### Module Not Found

Ensure you're in the project root directory and virtual environment is activated:

```bash
cd ava-telecom-churn
source venv/bin/activate  # or venv\Scripts\activate on Windows
```

### Out of Memory

For large datasets, increase swap or reduce `text_max_features`:

```python
engineer = FeatureEngineer(
    text_max_features=2000,  # Reduced from 5000
    svd_components=30        # Reduced from 50
)
```

## IDE Setup

### VS Code

1. Install Python extension
2. Select interpreter: `Ctrl+Shift+P` → "Python: Select Interpreter"
3. Install Pylance for better intellisense
4. Create `.vscode/settings.json`:

```json
{
    "python.linting.enabled": true,
    "python.linting.flake8Enabled": true,
    "python.formatting.provider": "black",
    "[python]": {
        "editor.formatOnSave": true,
        "editor.defaultFormatter": "ms-python.python"
    }
}
```

### PyCharm

1. Create new project with existing interpreter
2. Point to `venv/bin/python` (or `venv\Scripts\python.exe`)
3. Enable pytest in Settings → Tools → Python Integrated Tools

## Next Steps

- Read [README.md](README.md) for usage
- Check [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines
- Review [examples/](examples/) for sample usage
