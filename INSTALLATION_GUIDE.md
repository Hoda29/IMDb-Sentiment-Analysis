# Installation and Setup Guide
## IMDb Sentiment Analysis Pipeline

---

## 🚀 Quick Setup (3 Steps)

### Step 1: Clone or Download Files
```bash
# Copy all these files to your project directory:
# - imdb_sentiment_analysis.py
# - quick_start_examples.py
# - requirements.txt
# - SENTIMENT_ANALYSIS_GUIDE.md
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Run the Pipeline
```bash
python imdb_sentiment_analysis.py
```

---

## 📋 System Requirements

### Minimum Requirements
- **OS**: Windows 10+, macOS 10.14+, or Linux (Ubuntu 18.04+)
- **Python**: 3.7, 3.8, 3.9, 3.10, 3.11, or 3.12
- **RAM**: 4GB minimum (8GB+ recommended for large datasets)
- **Disk Space**: 500MB for Python + libraries + generated files

### Recommended Setup
- **OS**: Linux (better performance)
- **Python**: 3.10+
- **RAM**: 16GB+ (for faster processing)
- **GPU**: Optional (for future deep learning extensions)

---

## 🔧 Detailed Installation Steps

### For Windows Users

#### Step 1: Install Python
1. Download Python from https://www.python.org/downloads/
2. **Important**: Check "Add Python to PATH" during installation
3. Verify installation:
   ```bash
   python --version
   pip --version
   ```

#### Step 2: Create Virtual Environment (Recommended)
```bash
# Navigate to your project directory
cd path_to_your_project

# Create virtual environment
python -m venv sentiment_env

# Activate virtual environment
sentiment_env\Scripts\activate

# You should see (sentiment_env) at the start of your terminal
```

#### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

#### Step 4: Verify Installation
```bash
python -c "import pandas, numpy, sklearn, nltk; print('All packages installed successfully!')"
```

#### Step 5: Download NLTK Data
```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

#### Step 6: Run the Pipeline
```bash
python imdb_sentiment_analysis.py
```

---

### For macOS Users

#### Step 1: Install Python
```bash
# Using Homebrew (recommended)
brew install python3

# Or download from https://www.python.org/downloads/

# Verify installation
python3 --version
pip3 --version
```

#### Step 2: Create Virtual Environment
```bash
cd path_to_your_project

# Create virtual environment
python3 -m venv sentiment_env

# Activate virtual environment
source sentiment_env/bin/activate
```

#### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

#### Step 4: Download NLTK Data
```bash
python3 << EOF
import nltk
nltk.download('stopwords')
nltk.download('punkt')
EOF
```

#### Step 5: Run the Pipeline
```bash
python3 imdb_sentiment_analysis.py
```

---

### For Linux Users (Ubuntu/Debian)

#### Step 1: Install Python and pip
```bash
sudo apt-get update
sudo apt-get install python3 python3-pip python3-venv
python3 --version
```

#### Step 2: Create Virtual Environment
```bash
cd path_to_your_project
python3 -m venv sentiment_env
source sentiment_env/bin/activate
```

#### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

#### Step 4: Download NLTK Data
```bash
python3 -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

#### Step 5: Run the Pipeline
```bash
python3 imdb_sentiment_analysis.py
```

---

## 🐍 Virtual Environment Setup (Recommended)

### Why Use Virtual Environments?
- **Isolation**: Keep project dependencies separate from system Python
- **Reproducibility**: Exact same environment on different machines
- **Safety**: Won't break other Python projects

### Quick Commands

```bash
# Create virtual environment
python -m venv sentiment_env

# Activate (Windows)
sentiment_env\Scripts\activate

# Activate (macOS/Linux)
source sentiment_env/bin/activate

# Install packages in virtual environment
pip install -r requirements.txt

# Deactivate when done
deactivate
```

---

## 📦 Dependency Details

### Core Dependencies

#### pandas (>=1.3.0)
- **Purpose**: Data manipulation and analysis
- **Size**: ~50MB
- **Used for**: Loading CSV files, data exploration

```bash
pip install pandas>=1.3.0
```

#### numpy (>=1.20.0)
- **Purpose**: Numerical computing
- **Size**: ~30MB
- **Used for**: Array operations, mathematical functions

```bash
pip install numpy>=1.20.0
```

#### scikit-learn (>=1.0.0)
- **Purpose**: Machine learning library
- **Size**: ~100MB
- **Components Used**:
  - `TfidfVectorizer`: Text to numerical features
  - `CountVectorizer`: Alternative vectorization
  - `MultinomialNB`: Naive Bayes classifier
  - `LogisticRegression`: Logistic regression classifier
  - `train_test_split`: Data splitting
  - `Classification metrics`: Model evaluation

```bash
pip install scikit-learn>=1.0.0
```

#### nltk (>=3.6.0)
- **Purpose**: Natural language processing
- **Size**: ~50MB
- **Components Used**:
  - `stopwords`: Common English words to remove
  - `tokenize.word_tokenize`: Text tokenization

```bash
pip install nltk>=3.6.0
```

#### matplotlib (>=3.4.0)
- **Purpose**: Data visualization
- **Size**: ~20MB
- **Used for**: Creating plots and charts

```bash
pip install matplotlib>=3.4.0
```

#### seaborn (>=0.11.0)
- **Purpose**: Statistical data visualization
- **Size**: ~10MB
- **Used for**: Enhanced plotting (e.g., heatmaps for confusion matrices)

```bash
pip install seaborn>=0.11.0
```

---

## ⚠️ Troubleshooting Installation

### Issue: "pip command not found"
**Solution**: Ensure pip is installed and in your PATH
```bash
# Windows
python -m pip --version

# macOS/Linux
python3 -m pip --version

# Install missing pip
python -m ensurepip --upgrade
```

### Issue: "No module named 'pandas'" after installation
**Solution**: Verify virtual environment is activated
```bash
# Check if activated (you should see environment name in parentheses)
which python  # macOS/Linux
where python  # Windows

# If not activated, activate it
source sentiment_env/bin/activate  # macOS/Linux
sentiment_env\Scripts\activate      # Windows

# Then try importing again
python -c "import pandas; print('OK')"
```

### Issue: Permission denied during installation
**Solution**: Use user installation or virtual environment
```bash
# User installation (not recommended)
pip install --user pandas

# Better: Use virtual environment
python -m venv sentiment_env
source sentiment_env/bin/activate
pip install -r requirements.txt
```

### Issue: NLTK data not found
**Solution**: Download NLTK resources
```python
import nltk

# Interactive download
nltk.download()  # Opens GUI window to select data

# Or download specific resources
nltk.download('stopwords')
nltk.download('punkt')
```

### Issue: Incompatible Python version
**Solution**: Check Python version and update if needed
```bash
# Check current version
python --version

# Install specific Python version
# Windows: Download from python.org
# macOS: brew install python@3.10
# Linux: sudo apt-get install python3.10
```

### Issue: Out of memory during processing
**Solution**: Use smaller dataset or reduce features
```python
# In imdb_sentiment_analysis.py, modify:
extract_features(X_train, X_test, max_features=2000)  # Reduced from 5000
```

---

## 🔍 Verification Checklist

After installation, verify everything works:

```bash
# 1. Python version (should be 3.7+)
python --version

# 2. All packages installed
pip list | grep -E "pandas|numpy|scikit|nltk|matplotlib|seaborn"

# 3. Import all modules
python << EOF
print("Importing packages...")
import pandas as pd
print("✓ pandas")
import numpy as np
print("✓ numpy")
import sklearn
print("✓ scikit-learn")
import nltk
print("✓ nltk")
import matplotlib.pyplot as plt
print("✓ matplotlib")
import seaborn as sns
print("✓ seaborn")
print("\nAll packages imported successfully!")
EOF

# 4. NLTK data available
python << EOF
import nltk
try:
    nltk.data.find('corpora/stopwords')
    print("✓ Stopwords available")
except LookupError:
    print("✗ Need to download stopwords")
    nltk.download('stopwords')
EOF

# 5. Run quick test
python << EOF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
print("✓ ML pipeline working!")
EOF
```

---

## 🚀 Running the Pipeline

### Basic Execution
```bash
# With sample data
python imdb_sentiment_analysis.py

# With your own CSV file
python << EOF
from imdb_sentiment_analysis import main
df, results, metrics, vectorizer, figures = main('path_to_your_file.csv')
EOF
```

### Running Examples
```bash
# Run all quick start examples
python quick_start_examples.py
```

### Expected Output
```
======================================================================
IMDb MOVIE REVIEW SENTIMENT ANALYSIS PIPELINE
======================================================================

STEP 1: LOADING DATA
...
✓ Data loaded successfully from imdb_reviews.csv
  Dataset shape: (10000, 2)
...
```

---

## 📊 Output Files Generated

After running the pipeline, you'll get:

```
sentiment_distribution.png          # Dataset class distribution
model_comparison.png                # Performance metrics comparison
important_words_nb.png              # Naive Bayes feature importance
important_words_lr.png              # Logistic Regression feature importance
word_frequency.png                  # Most frequent words by sentiment
confusion_matrices.png              # Model confusion matrices
```

---

## 🔄 Updating Dependencies

### Check for Updates
```bash
pip list --outdated
```

### Update Specific Package
```bash
pip install --upgrade pandas
pip install --upgrade numpy
```

### Update All Packages
```bash
pip install -r requirements.txt --upgrade
```

---

## 🐳 Docker Setup (Optional)

### Create Dockerfile
```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# Download NLTK data
RUN python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"

COPY . .

CMD ["python", "imdb_sentiment_analysis.py"]
```

### Build and Run
```bash
# Build image
docker build -t sentiment-analysis .

# Run container
docker run -v $(pwd)/output:/app/output sentiment-analysis
```

---

## 📚 Additional Resources

### Documentation
- **Main Guide**: SENTIMENT_ANALYSIS_GUIDE.md
- **Examples**: quick_start_examples.py
- **Source Code**: imdb_sentiment_analysis.py

### Learning Resources
- [scikit-learn Documentation](https://scikit-learn.org/)
- [NLTK Documentation](https://www.nltk.org/)
- [Pandas Documentation](https://pandas.pydata.org/)
- [Sentiment Analysis Tutorial](https://github.com/practical-nlp)

### Datasets
- [Kaggle IMDb Reviews](https://www.kaggle.com/datasets/krystalliu152/imbd-movie-reviewnlp)
- [IMDB Large Movie Review Dataset](http://ai.stanford.edu/~amaas/data/sentiment/)

---

## 💬 Getting Help

### Common Issues and Solutions

**Slow Performance**
- Reduce `max_features` in TfidfVectorizer
- Use smaller dataset for testing
- Run on machine with more RAM

**Package Conflicts**
- Use fresh virtual environment
- Clear pip cache: `pip cache purge`
- Reinstall from scratch

**Model Performance Issues**
- Check data quality and balance
- Try different preprocessing parameters
- Collect more training data

---

## ✅ Success Checklist

Before you start:
- [ ] Python 3.7+ installed and in PATH
- [ ] All dependencies from requirements.txt installed
- [ ] Virtual environment created and activated (recommended)
- [ ] NLTK data downloaded (stopwords, punkt)
- [ ] CSV file ready (if using own data)
- [ ] Adequate disk space (~1GB for processing)

---

## 📞 Support

For issues or questions:
1. Check SENTIMENT_ANALYSIS_GUIDE.md FAQ section
2. Review error messages carefully
3. Ensure Python version compatibility
4. Reinstall packages if needed
5. Check Kaggle dataset page for data format

---

**Last Updated**: February 2026
**Version**: 1.0
