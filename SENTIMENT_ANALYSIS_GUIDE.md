# IMDb Movie Review Sentiment Analysis Pipeline
## Complete Documentation and Usage Guide

---

## 📋 Overview

This Python script implements a comprehensive sentiment analysis pipeline for IMDb movie reviews. It demonstrates end-to-end machine learning workflow including data loading, text preprocessing, feature extraction, model training, evaluation, and visualization.

**Key Features:**
- Binary sentiment classification (positive/negative)
- Multiple preprocessing techniques (lowercasing, stopword removal, special character handling)
- TF-IDF feature extraction with unigrams and bigrams
- Two classifier models: Naive Bayes and Logistic Regression
- Comprehensive evaluation metrics (accuracy, precision, recall, F1-score, ROC-AUC)
- Word importance analysis for interpretability
- Rich visualizations of model performance and linguistic patterns

---

## 🔧 Requirements

### Python Version
- Python 3.7 or higher

### Required Libraries
```bash
pip install pandas numpy matplotlib seaborn nltk scikit-learn
```

### Individual Package Versions (Recommended)
```bash
pandas>=1.3.0
numpy>=1.20.0
matplotlib>=3.4.0
seaborn>=0.11.0
nltk>=3.6.0
scikit-learn>=1.0.0
```

### Download NLTK Resources
The script automatically downloads required NLTK data on first run:
- `stopwords` - English stopword corpus
- `punkt` - Tokenizer model

If you need to manually download these, run in Python:
```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
```

---

## 📦 Data Format

The script expects a CSV file with exactly **2 columns**:

| Column Name | Type | Description |
|------------|------|-------------|
| `sentiment` | string | Binary label: "positive" or "negative" |
| `review` | string | Movie review text content |

### Example Format
```csv
sentiment,review
positive,"This movie was absolutely fantastic! I loved every minute of it."
negative,"Terrible film, waste of time and money."
positive,"Great acting and wonderful cinematography throughout."
negative,"Boring plot and poor dialogue, very disappointing."
```

### Downloading Data from Kaggle
The dataset is available at: https://www.kaggle.com/datasets/krystalliu152/imbd-movie-reviewnlp

**Steps to download:**
1. Go to the Kaggle dataset page
2. Click "Download" button
3. Extract the CSV file
4. Place it in your working directory

---

## 🚀 How to Use

### Basic Usage with Sample Data
```python
from imdb_sentiment_analysis import main

# Run with sample data (if no CSV file available)
df, results, metrics, vectorizer, figures = main()
```

### Usage with Your CSV File
```python
from imdb_sentiment_analysis import main

# Specify path to your CSV file
df, results, metrics, vectorizer, figures = main('path_to_your_file.csv')
```

### Advanced Usage: Step-by-Step
```python
import pandas as pd
from imdb_sentiment_analysis import (
    TextPreprocessor, extract_features, train_models,
    evaluate_models, analyze_word_patterns, plot_important_words
)
from sklearn.model_selection import train_test_split

# 1. Load data
df = pd.read_csv('your_data.csv')

# 2. Preprocess
preprocessor = TextPreprocessor()
processed_reviews = [preprocessor.clean_text(review) for review in df['review']]
processed_reviews = [preprocessor.remove_stopwords(review) for review in processed_reviews]

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(
    processed_reviews,
    (df['sentiment'] == 'positive').astype(int),
    test_size=0.2,
    random_state=42
)

# 4. Extract features
X_train_vec, X_test_vec, vectorizer = extract_features(X_train, X_test)

# 5. Train models
results = train_models(X_train_vec, X_test_vec, y_train, y_test)

# 6. Evaluate
metrics = evaluate_models(results, y_test)
print(metrics)
```

---

## 📊 Pipeline Steps

### Step 1: Data Loading
- Reads CSV file with sentiment and review columns
- Validates data structure
- Displays basic statistics (shape, missing values, distribution)
- **Output:** DataFrame with raw reviews and labels

### Step 2: Text Preprocessing
Applies the following cleaning operations:
- **Lowercasing**: Converts all text to lowercase for uniformity
- **URL Removal**: Strips HTTP/HTTPS links using regex
- **Special Character Removal**: Keeps only alphanumeric characters and spaces
- **Whitespace Normalization**: Removes extra spaces and line breaks
- **Stopword Removal**: Filters out 179 common English words (e.g., "the", "a", "is")

**TextPreprocessor Class Methods:**
- `clean_text(text)` - Basic cleaning
- `remove_urls(text)` - Remove URLs
- `remove_stopwords(text)` - Remove stopwords
- `preprocess_corpus(texts)` - Full pipeline

### Step 3: Train-Test Split
- Splits data into 80% training and 20% testing
- **Stratification**: Maintains sentiment distribution in both sets
- Ensures balanced representation of positive/negative reviews

### Step 4: Feature Extraction
Converts text to numerical vectors using **TF-IDF** (Term Frequency-Inverse Document Frequency):

**Configuration:**
- **max_features**: 5000 (most important features)
- **min_df**: 2 (ignore terms in only 1 document)
- **max_df**: 0.95 (ignore very common terms)
- **ngram_range**: (1, 2) (unigrams and bigrams)
- **sublinear_tf**: True (dampen term frequency scaling)

**Output:** Sparse matrices with shape (n_samples, 5000)

### Step 5: Model Training
Two classifiers are trained and compared:

#### Naive Bayes (MultinomialNB)
- **Why**: Fast, interpretable, works well with text data
- **Algorithm**: Probabilistic classifier based on Bayes' theorem
- **Advantages**: Excellent baseline, provides feature importance via log-probabilities

#### Logistic Regression
- **Why**: Stronger baseline, provides calibrated probabilities
- **Configuration**: max_iter=1000, random_state=42
- **Advantages**: Better generalization, feature coefficients directly interpretable

### Step 6: Model Evaluation
Comprehensive evaluation metrics for each model:

| Metric | Description | Formula | Interpretation |
|--------|-------------|---------|-----------------|
| **Accuracy** | Overall correctness | (TP+TN)/(TP+TN+FP+FN) | 0-1, higher is better |
| **Precision** | Positive prediction reliability | TP/(TP+FP) | Reduces false positives |
| **Recall** | Positive detection rate | TP/(TP+FN) | Reduces false negatives |
| **F1-Score** | Harmonic mean | 2·(Precision·Recall)/(Precision+Recall) | Balanced metric (0-1) |
| **ROC-AUC** | Curve under ROC | Area under curve | Probability ranking (0-1) |

**Classification Report includes:**
- Per-class metrics
- Confusion matrix (TP, TN, FP, FN)
- Weighted averages

### Step 7: Word Pattern Analysis
Identifies most predictive and most frequent words:

**Feature Importance Methods:**
1. **Naive Bayes**: Extracts log-probabilities for each feature
   - Shows which words the model considers most indicative of each class
   - Higher values = stronger sentiment indicators

2. **Logistic Regression**: Uses model coefficients
   - Positive coefficients = positive sentiment indicators
   - Negative coefficients = negative sentiment indicators

3. **Word Frequency**: Counts occurrence in each sentiment group
   - Shows most common words in positive vs negative reviews
   - Independent of model weights

### Step 8: Visualizations
Six comprehensive visualizations are generated:

1. **Sentiment Distribution**
   - Bar chart showing positive/negative review counts
   - Helps identify class imbalance

2. **Model Comparison**
   - Grouped bar chart comparing all metrics across models
   - Easy identification of best performer

3. **Important Words (Naive Bayes)**
   - Horizontal bar chart of top 15 positive and negative indicators
   - Model-specific feature importance

4. **Important Words (Logistic Regression)**
   - Similar to Naive Bayes but using LR coefficients
   - Allows model comparison

5. **Word Frequency**
   - Most common words in each sentiment class
   - Linguistic pattern discovery

6. **Confusion Matrices**
   - True Positives, False Positives, True Negatives, False Negatives
   - Visual model comparison

---

## 📈 Interpretation Guide

### Understanding the Metrics
- **High Accuracy, Low Recall**: Model misses positive cases (too many false negatives)
- **High Accuracy, Low Precision**: Model incorrectly labels reviews as positive (too many false positives)
- **Balanced F1-Score**: Good tradeoff between precision and recall

### Word Analysis Insights
**Positive Sentiment Indicators:**
- Words like "excellent", "great", "amazing", "love", "fantastic"
- Often appear in positive reviews and contribute to positive predictions

**Negative Sentiment Indicators:**
- Words like "bad", "terrible", "waste", "awful", "horrible"
- Often appear in negative reviews and contribute to negative predictions

**Neutral Words:**
- Words like "movie", "film" appear frequently but don't strongly indicate sentiment
- These are handled by min_df and max_df parameters

### Feature Selection Impact
- **ngram_range=(1,2)**: Captures phrases like "not good" which are more informative than single words
- **min_df=2**: Removes very rare words that may be typos or irrelevant
- **max_df=0.95**: Removes very common words (filtered by stopword removal already)
- **sublinear_tf=True**: Reduces weight of very frequent terms

---

## 🔍 Key Classes and Functions

### TextPreprocessor Class
```python
preprocessor = TextPreprocessor()

# Clean text
cleaned = preprocessor.clean_text("This movie is GREAT!!!")
# Output: "this movie is great"

# Remove stopwords
processed = preprocessor.remove_stopwords(cleaned)
# Output: "movie great"

# Full pipeline on corpus
processed_corpus = preprocessor.preprocess_corpus(review_list)
```

### Feature Extraction
```python
X_train_vec, X_test_vec, vectorizer = extract_features(
    X_train, X_test, 
    method='tfidf',  # or 'count'
    max_features=5000
)

# Get feature names (word tokens)
feature_names = vectorizer.get_feature_names_out()
print(f"Extracted {len(feature_names)} features")
```

### Model Training
```python
results = train_models(X_train_vec, X_test_vec, y_train, y_test)

# Access results
nb_model = results['Naive Bayes']['model']
nb_predictions = results['Naive Bayes']['predictions']
nb_probabilities = results['Naive Bayes']['probabilities']
```

### Model Evaluation
```python
metrics_df = evaluate_models(results, y_test)
print(metrics_df)

# Best model
best_model_name = metrics_df.loc[metrics_df['F1-Score'].idxmax(), 'Model']
print(f"Best model: {best_model_name}")
```

### Word Analysis
```python
positive_words, negative_words = extract_important_words(
    model, vectorizer, top_n=15
)

print(f"Top positive words: {positive_words['words']}")
print(f"Top negative words: {negative_words['words']}")
```

---

## 💡 Tips and Best Practices

### Data Preparation
1. **Clean inconsistent formatting**: Ensure consistency in sentiment labels ("positive"/"negative")
2. **Handle missing values**: Remove or impute reviews with empty text
3. **Balance classes**: If imbalanced, consider using class_weight in LogisticRegression
4. **Check for data quality**: Look for duplicate reviews, fake reviews, or spam

### Hyperparameter Tuning
```python
# Try different TF-IDF parameters
vectorizer = TfidfVectorizer(
    max_features=3000,  # Reduce for faster training
    min_df=5,           # Increase to filter rare words
    max_df=0.9,         # Adjust common word threshold
    ngram_range=(1, 3)  # Add trigrams for more context
)

# Try different Naive Bayes smoothing
nb_model = MultinomialNB(alpha=0.5)  # Lower alpha = less smoothing

# Try different Logistic Regression parameters
lr_model = LogisticRegression(
    C=0.5,              # Inverse regularization strength
    max_iter=2000,
    class_weight='balanced'  # Handle class imbalance
)
```

### Improving Model Performance
1. **Collect more data**: More training examples improve generalization
2. **Feature engineering**: Create custom features (e.g., negation handling)
3. **Text normalization**: Handle contractions ("don't" → "do not")
4. **Ensemble methods**: Combine multiple models for better predictions
5. **Cross-validation**: Use k-fold CV for more robust evaluation

### Handling Special Cases
```python
# Custom stopword list
preprocessor.stop_words = set(stopwords.words('english'))
preprocessor.stop_words.discard('not')  # Keep "not" for negation

# Handle negations (e.g., "not good")
# Use bigrams in TfidfVectorizer for capturing such patterns
```

---

## 🐛 Troubleshooting

### Issue: "FileNotFoundError: No such file or directory"
**Solution**: Ensure CSV file path is correct and file exists
```python
# Check file path
import os
print(os.path.exists('imdb_reviews.csv'))  # Should print True

# Use absolute path if necessary
df = load_data('/absolute/path/to/imdb_reviews.csv')
```

### Issue: "ValueError: cannot convert float NaN to integer"
**Solution**: Check for missing values in sentiment column
```python
# Remove rows with missing sentiments
df = df.dropna(subset=['sentiment'])
print(df.isnull().sum())  # Should show 0 for all columns
```

### Issue: Poor model performance (low accuracy)
**Solutions**:
- Check data quality and class distribution
- Try different vectorizer parameters
- Increase training data size
- Use different preprocessing (e.g., lemmatization)

### Issue: Memory error with large datasets
**Solutions**:
- Reduce max_features in vectorizer
- Process data in batches
- Use sparse matrix operations
- Consider sampling the data

### Issue: "LookupError: nltk_data" for stopwords
**Solution**: Download NLTK resources
```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
```

---

## 📊 Expected Output Example

```
======================================================================
IMDb MOVIE REVIEW SENTIMENT ANALYSIS PIPELINE
======================================================================

======================================================================
STEP 1: LOADING DATA
======================================================================
✓ Data loaded successfully
  Dataset shape: (10000, 2)
  Columns: ['review', 'sentiment']

Sentiment distribution:
positive    5000
negative    5000

...

======================================================================
STEP 5: MODEL EVALUATION
======================================================================

Naive Bayes:
  Accuracy:  0.8850
  Precision: 0.8765
  Recall:    0.8954
  F1-Score:  0.8858
  ROC-AUC:   0.9625

Logistic Regression:
  Accuracy:  0.8920
  Precision: 0.8856
  Recall:    0.8989
  F1-Score:  0.8922
  ROC-AUC:   0.9681

======================================================================
FINAL SUMMARY
======================================================================

Model Performance Summary:
           Model  Accuracy  Precision    Recall  F1-Score   ROC-AUC
  Naive Bayes     0.8850     0.8765     0.8954    0.8858    0.9625
Logistic Regression 0.8920    0.8856     0.8989    0.8922    0.9681

Best Model: Logistic Regression
  F1-Score: 0.8922
```

---

## 📚 References

### Machine Learning Concepts
- Binary Classification: https://en.wikipedia.org/wiki/Binary_classification
- Naive Bayes: https://en.wikipedia.org/wiki/Naive_Bayes_classifier
- Logistic Regression: https://en.wikipedia.org/wiki/Logistic_regression
- TF-IDF: https://en.wikipedia.org/wiki/Tf%E2%80%93idf

### Libraries Documentation
- Scikit-learn: https://scikit-learn.org/
- NLTK: https://www.nltk.org/
- Pandas: https://pandas.pydata.org/
- Matplotlib: https://matplotlib.org/

### Kaggle Dataset
- IMDb Movie Review-NLP: https://www.kaggle.com/datasets/krystalliu152/imbd-movie-reviewnlp

---

## 📝 License

This script is provided as-is for educational and research purposes.

---

## 🤝 Contributing

Suggestions for improvements:
- Add support for multi-class classification
- Implement deep learning models (Neural Networks)
- Add cross-validation and hyperparameter tuning
- Support for multiple languages
- Real-time prediction interface

---

## ❓ FAQ

**Q: Can I use this for non-English reviews?**
A: The current implementation is optimized for English. For other languages, you'll need to adjust the stopwords and stemming/lemmatization accordingly.

**Q: What if my data is imbalanced?**
A: Use `class_weight='balanced'` in LogisticRegression or adjust the training set using oversampling/undersampling techniques.

**Q: Can I use pre-trained models instead?**
A: Yes, you can use BERT, GPT, or other transformer models for better performance. This script provides a classical ML baseline.

**Q: How do I deploy this model in production?**
A: Use Flask/FastAPI to create a REST API, pickle/joblib to save the model, and Docker for containerization.

**Q: What's the difference between Naive Bayes and Logistic Regression?**
A: Naive Bayes is faster and works well as a baseline; Logistic Regression is more flexible and often achieves better accuracy.

---

**Last Updated**: February 2026
**Version**: 1.0
**Author**: Machine Learning Pipeline Developer
