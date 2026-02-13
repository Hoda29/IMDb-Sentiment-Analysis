# Quick Reference Card
## IMDb Sentiment Analysis Pipeline

---

## 🚀 Installation (One-Liner)
```bash
pip install -r requirements.txt && python imdb_sentiment_analysis.py
```

---

## 📂 Files at a Glance

| File | Purpose | Lines | Time to Read |
|------|---------|-------|--------------|
| `imdb_sentiment_analysis.py` | Main pipeline code | 800+ | 20 min |
| `quick_start_examples.py` | 10 practical examples | 400+ | 10 min |
| `README.md` | Project overview | 500+ | 15 min |
| `SENTIMENT_ANALYSIS_GUIDE.md` | Technical deep dive | 800+ | 30 min |
| `INSTALLATION_GUIDE.md` | Setup guide | 500+ | 15 min |
| `requirements.txt` | Dependencies | 6 | < 1 min |
| `PROJECT_SUMMARY.md` | What's included | 400+ | 10 min |

---

## ⚡ Quick Commands

### Installation
```bash
# Basic install
pip install -r requirements.txt

# With virtual environment (recommended)
python -m venv sentiment_env
source sentiment_env/bin/activate  # or .../Scripts/activate on Windows
pip install -r requirements.txt
```

### Run Pipeline
```bash
# With sample data
python imdb_sentiment_analysis.py

# With your CSV file
python -c "from imdb_sentiment_analysis import main; main('your_file.csv')"
```

### Run Examples
```bash
python quick_start_examples.py
```

---

## 🔑 Key Classes & Functions

### TextPreprocessor
```python
from imdb_sentiment_analysis import TextPreprocessor

preprocessor = TextPreprocessor()
cleaned = preprocessor.clean_text("Text here")
processed = preprocessor.remove_stopwords(cleaned)
```

### Extract Features
```python
from imdb_sentiment_analysis import extract_features

X_train_vec, X_test_vec, vectorizer = extract_features(
    X_train, X_test, method='tfidf', max_features=5000
)
```

### Train Models
```python
from imdb_sentiment_analysis import train_models

results = train_models(X_train_vec, X_test_vec, y_train, y_test)
nb_model = results['Naive Bayes']['model']
lr_model = results['Logistic Regression']['model']
```

### Evaluate Models
```python
from imdb_sentiment_analysis import evaluate_models

metrics = evaluate_models(results, y_test)
print(metrics)  # DataFrame with all metrics
```

### Predict
```python
new_reviews_vec = vectorizer.transform(processed_reviews)
predictions = nb_model.predict(new_reviews_vec)
probabilities = nb_model.predict_proba(new_reviews_vec)
```

### Analyze Words
```python
from imdb_sentiment_analysis import extract_important_words

pos_words, neg_words = extract_important_words(
    nb_model, vectorizer, top_n=15
)
```

---

## 📊 Pipeline Overview

```
Raw Data
   ↓
[Load & Validate]
   ↓
Text Preprocessing
(lowercase, clean, remove stopwords)
   ↓
[Train-Test Split]
   ↓
Feature Extraction
(TF-IDF Vectorization)
   ↓
[Model Training]
├─ Naive Bayes
└─ Logistic Regression
   ↓
Model Evaluation
(Accuracy, Precision, Recall, F1, ROC-AUC)
   ↓
[Word Analysis]
Feature importance for each sentiment
   ↓
[Visualization]
6 high-quality PNG charts
```

---

## 📈 Expected Metrics

**Typical Performance on IMDb Data:**
- Accuracy: 85-89%
- Precision: 85-89%
- Recall: 85-89%
- F1-Score: 85-89%
- ROC-AUC: 93-97%

**Processing Time (10K reviews):**
- Training: 30-60 seconds
- Prediction: <100ms per review

---

## 📋 Data Format Required

```csv
sentiment,review
positive,"This movie was fantastic!"
negative,"Terrible waste of time."
```

**Requirements:**
- CSV format
- Exactly 2 columns: 'sentiment' and 'review'
- Sentiment values: "positive" or "negative"
- No empty reviews

---

## 🎯 Most Common Use Cases

### Case 1: Quick Baseline
```python
from imdb_sentiment_analysis import main
df, results, metrics, vec, figs = main('data.csv')
print(metrics)
```

### Case 2: Predict New Review
```python
new_review = "Great movie!"
processed = preprocessor.remove_stopwords(
    preprocessor.clean_text(new_review))
X = vectorizer.transform([processed])
sentiment = "Positive" if model.predict(X)[0] == 1 else "Negative"
```

### Case 3: Find Important Words
```python
from imdb_sentiment_analysis import extract_important_words
pos_words, neg_words = extract_important_words(model, vectorizer)
print(pos_words['words'][:10])
```

### Case 4: Save Model
```python
import joblib
joblib.dump(model, 'sentiment_model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')
```

---

## 🔧 Key Hyperparameters to Tune

### TF-IDF Vectorizer
```python
TfidfVectorizer(
    max_features=5000,      # Increase for more features
    min_df=2,               # Increase to filter rare words
    max_df=0.95,            # Decrease to filter common words
    ngram_range=(1, 2),     # Change to (1, 3) for trigrams
    sublinear_tf=True       # Set False for linear scaling
)
```

### Naive Bayes
```python
MultinomialNB(
    alpha=1.0               # Lower = less smoothing
)
```

### Logistic Regression
```python
LogisticRegression(
    C=1.0,                  # Lower = stronger regularization
    max_iter=1000,          # Increase for larger datasets
    class_weight='balanced' # For imbalanced data
)
```

---

## 📊 Evaluation Metrics Explained

| Metric | Formula | What It Measures | Ideal Value |
|--------|---------|------------------|-------------|
| **Accuracy** | (TP+TN)/(Total) | Overall correctness | 1.0 |
| **Precision** | TP/(TP+FP) | Positive prediction reliability | 1.0 |
| **Recall** | TP/(TP+FN) | Positive detection rate | 1.0 |
| **F1-Score** | 2·(Prec·Rec)/(Prec+Rec) | Balanced metric | 1.0 |
| **ROC-AUC** | Area under curve | Probability ranking | 1.0 |

**When to optimize:**
- **Precision**: When false positives are costly
- **Recall**: When false negatives are costly
- **F1-Score**: When you want balance
- **ROC-AUC**: For overall performance ranking

---

## ⚙️ System Requirements

**Minimum:**
- OS: Windows 10+, macOS 10.14+, Linux (Ubuntu 18.04+)
- Python: 3.7+
- RAM: 4GB
- Disk: 500MB

**Recommended:**
- Python: 3.10+
- RAM: 16GB+
- CPU: Multi-core processor

---

## 🐛 Troubleshooting Checklist

- [ ] Python version is 3.7+ (`python --version`)
- [ ] All packages installed (`pip list`)
- [ ] Virtual environment activated (if using one)
- [ ] CSV file exists and has correct format
- [ ] NLTK data downloaded (`python -c "import nltk; nltk.download('stopwords')"`)
- [ ] Disk space available for output files
- [ ] No permission issues in working directory

**Still stuck?** → See INSTALLATION_GUIDE.md

---

## 🎓 Learning Resources

### In This Package
- README.md - Overview & quick start
- INSTALLATION_GUIDE.md - Setup help
- SENTIMENT_ANALYSIS_GUIDE.md - Technical deep dive
- quick_start_examples.py - Code examples
- imdb_sentiment_analysis.py - Source code

### External
- [scikit-learn](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction)
- [NLTK](https://www.nltk.org/)
- [Pandas](https://pandas.pydata.org/docs/)

---

## 📞 Quick Help

**Q: How do I use my own data?**
A: Prepare a CSV with 'sentiment' and 'review' columns, then:
```python
from imdb_sentiment_analysis import main
main('your_file.csv')
```

**Q: How do I improve accuracy?**
A: Try reducing min_df, increasing features, or collecting more data.

**Q: Can I save the model?**
A: Yes! Use `joblib.dump(model, 'file.pkl')`

**Q: What if accuracy is low?**
A: Check data quality, class balance, and try different preprocessing.

**Q: Can I use GPU?**
A: Current version uses CPU. GPU support coming in future versions.

---

## 📊 Output Files Generated

```
sentiment_distribution.png    - Dataset visualization
model_comparison.png          - Performance comparison
important_words_nb.png        - Naive Bayes features
important_words_lr.png        - Logistic Regression features
word_frequency.png            - Word frequency analysis
confusion_matrices.png        - Error analysis
```

---

## ✨ Key Features Checklist

- ✅ Load & preprocess IMDb reviews
- ✅ TF-IDF feature extraction
- ✅ Train multiple models
- ✅ Compare model performance
- ✅ Identify important words
- ✅ Generate visualizations
- ✅ Full documentation
- ✅ Production-ready code

---

## 🚀 Next Steps

1. **Read**: README.md (5 min)
2. **Install**: Run `pip install -r requirements.txt` (2 min)
3. **Run**: Execute `python imdb_sentiment_analysis.py` (1 min)
4. **Explore**: Check generated visualizations (2 min)
5. **Learn**: Read SENTIMENT_ANALYSIS_GUIDE.md (30 min)
6. **Experiment**: Modify parameters and rerun (10 min)
7. **Deploy**: Save and use model in production

---

## 📞 Support

| Issue | Solution | File |
|-------|----------|------|
| Installation fails | See detailed steps | INSTALLATION_GUIDE.md |
| How to use | Check examples | quick_start_examples.py |
| Technical questions | Read documentation | SENTIMENT_ANALYSIS_GUIDE.md |
| Understanding pipeline | See overview | README.md |
| Model performance | See tips & tuning | SENTIMENT_ANALYSIS_GUIDE.md |

---

**Version**: 1.0 | **Updated**: February 2026 | **Status**: Production Ready

**Ready to start? Run:** `python imdb_sentiment_analysis.py`
