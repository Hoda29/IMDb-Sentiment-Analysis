# IMDb Movie Review Sentiment Analysis Pipeline

## 🎬 Project Overview

A complete **end-to-end machine learning pipeline** for binary sentiment classification of IMDb movie reviews. This project demonstrates professional-grade NLP and ML practices including data preprocessing, feature engineering, model training, evaluation, and visualization.

**Key Achievements:**
- ✅ Loads and processes real-world IMDb review data
- ✅ Implements advanced text preprocessing (lowercasing, stopword removal, special character handling)
- ✅ Converts text to numerical features using TF-IDF vectorization
- ✅ Trains and compares multiple classifiers (Naive Bayes + Logistic Regression baseline)
- ✅ Provides comprehensive model evaluation metrics
- ✅ Identifies and visualizes most predictive words for each sentiment
- ✅ Generates publication-quality visualizations
- ✅ Includes complete documentation and examples

---

## 📁 Project Structure

```
sentiment-analysis/
├── imdb_sentiment_analysis.py       # Main pipeline script (800+ lines)
├── quick_start_examples.py          # 10 practical usage examples
├── SENTIMENT_ANALYSIS_GUIDE.md      # Complete technical documentation
├── INSTALLATION_GUIDE.md            # Setup and troubleshooting guide
├── requirements.txt                 # Python dependencies
├── README.md                        # This file
└── output/                          # Generated files (created at runtime)
    ├── sentiment_distribution.png
    ├── model_comparison.png
    ├── important_words_nb.png
    ├── important_words_lr.png
    ├── word_frequency.png
    └── confusion_matrices.png
```

---

## 🚀 Quick Start

### 1. Installation (2 minutes)
```bash
# Clone or download files to your directory
git clone https://github.com/yourusername/sentiment-analysis.git
cd sentiment-analysis

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Pipeline (5 minutes)
```bash
# Run with sample data
python imdb_sentiment_analysis.py

# Or with your own CSV file
python -c "from imdb_sentiment_analysis import main; main('your_data.csv')"
```

### 3. View Results
- 6 high-quality visualizations generated as PNG files
- Model performance metrics printed to console
- Word importance analysis displayed

---

## 💾 Data Format

Your dataset must be a CSV file with **exactly 2 columns**:

```csv
sentiment,review
positive,"This movie was absolutely fantastic! I loved every minute."
negative,"Terrible film, complete waste of time."
```

**Download IMDb dataset:**
- Source: https://www.kaggle.com/datasets/krystalliu152/imbd-movie-reviewnlp
- Format: CSV with 'sentiment' and 'review' columns

---

## 🔧 Technical Pipeline

### Step 1: Data Loading
- Reads CSV file with sentiment labels and review text
- Validates data structure and checks for missing values
- Displays dataset statistics and distribution

### Step 2: Text Preprocessing
- **Lowercasing**: Converts to lowercase for uniformity
- **URL Removal**: Strips HTTP/HTTPS links
- **Special Character Removal**: Keeps only alphanumeric and spaces
- **Whitespace Normalization**: Removes extra spaces
- **Stopword Removal**: Filters 179 common English words

### Step 3: Feature Extraction
- **TF-IDF Vectorizer** with:
  - 5,000 maximum features
  - Unigrams and bigrams (word pairs)
  - Sublinear TF scaling
  - Dynamic min/max document frequency

### Step 4: Model Training
Two classifiers trained and compared:

| Model | Advantages | Use Case |
|-------|-----------|----------|
| **Naive Bayes** | Fast, interpretable, excellent baseline | Quick baseline, feature analysis |
| **Logistic Regression** | Better generalization, calibrated probabilities | Production deployment |

### Step 5: Evaluation
Comprehensive metrics:
- **Accuracy**: Overall correctness
- **Precision**: Positive prediction reliability
- **Recall**: Positive detection rate
- **F1-Score**: Balanced performance metric
- **ROC-AUC**: Probability ranking quality
- **Confusion Matrix**: TP, TN, FP, FN breakdown

### Step 6: Feature Analysis
Extracts and visualizes:
- Top 15 positive sentiment indicators
- Top 15 negative sentiment indicators
- Most frequent words in each class
- Model-specific feature importance

### Step 7: Visualization
Generates 6 professional plots:
1. **Sentiment Distribution** - Dataset class balance
2. **Model Comparison** - Performance across metrics
3. **Important Words (NB)** - Naive Bayes feature importance
4. **Important Words (LR)** - Logistic Regression feature importance
5. **Word Frequency** - Most common words by sentiment
6. **Confusion Matrices** - Model error analysis

---

## 📊 Expected Results

### Sample Output
```
======================================================================
IMDb MOVIE REVIEW SENTIMENT ANALYSIS PIPELINE
======================================================================

STEP 1: LOADING DATA
✓ Data loaded successfully
  Dataset shape: (10000, 2)
  
Sentiment distribution:
  positive    5000 (50.0%)
  negative    5000 (50.0%)

...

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

BEST MODEL: Logistic Regression (F1-Score: 0.8922)
```

---

## 📚 Documentation

### Quick References
- **Installation**: See `INSTALLATION_GUIDE.md` for detailed setup instructions
- **Technical Details**: See `SENTIMENT_ANALYSIS_GUIDE.md` for comprehensive documentation
- **Code Examples**: See `quick_start_examples.py` for 10 practical examples

### Main Documentation Files

#### INSTALLATION_GUIDE.md (500+ lines)
- System requirements and compatibility
- Step-by-step installation for Windows/macOS/Linux
- Virtual environment setup
- Dependency details and troubleshooting
- Docker setup (optional)

#### SENTIMENT_ANALYSIS_GUIDE.md (800+ lines)
- Complete pipeline documentation
- Data format specifications
- Detailed API reference
- Interpretation guide
- Hyperparameter tuning tips
- Troubleshooting FAQ

#### quick_start_examples.py (400+ lines)
- Example 1: Run with sample data
- Example 2: Use custom CSV file
- Example 3: Access trained models
- Example 4: Predict on new reviews
- Example 5: Feature importance analysis
- Example 6: Model comparison
- Example 7: Save models for production
- Example 8: Dataset exploration
- Example 9: Custom preprocessing
- Example 10: Batch processing

---

## 💡 Key Features

### Comprehensive Text Preprocessing
```python
preprocessor = TextPreprocessor()

# Clean, tokenize, and remove stopwords
cleaned = preprocessor.clean_text(review)
processed = preprocessor.remove_stopwords(cleaned)
```

### Multiple Vectorization Options
```python
# TF-IDF (default)
X_train_vec, X_test_vec, vectorizer = extract_features(
    X_train, X_test, method='tfidf', max_features=5000
)

# Count Vectorizer (alternative)
X_train_vec, X_test_vec, vectorizer = extract_features(
    X_train, X_test, method='count', max_features=5000
)
```

### Easy Model Training
```python
results = train_models(X_train_vec, X_test_vec, y_train, y_test)

# Access individual models
nb_model = results['Naive Bayes']['model']
lr_model = results['Logistic Regression']['model']
```

### Prediction on New Reviews
```python
new_reviews = [
    "This movie was fantastic!",
    "Terrible waste of time."
]

# Preprocess and predict
processed = [preprocessor.remove_stopwords(
    preprocessor.clean_text(r)) for r in new_reviews]
X_new = vectorizer.transform(processed)
predictions = nb_model.predict(X_new)
probabilities = nb_model.predict_proba(X_new)
```

### Word Analysis
```python
# Get top predictive words
positive_words, negative_words = extract_important_words(
    nb_model, vectorizer, top_n=15
)

print(f"Top positive indicators: {positive_words['words']}")
print(f"Top negative indicators: {negative_words['words']}")
```

### Professional Visualizations
```python
# Generate all visualizations
fig1 = plot_sentiment_distribution(df)
fig2 = plot_model_comparison(metrics_df)
fig3 = plot_important_words(nb_model, vectorizer)
fig4 = plot_word_frequency(pos_words, neg_words)
```

---

## 🎯 Use Cases

### Educational
- Learning ML pipeline architecture
- Understanding NLP preprocessing
- Studying sentiment analysis techniques
- Benchmarking different classifiers

### Research
- Baseline model for novel NLP methods
- Feature importance analysis
- Sentiment analysis on movie reviews
- Text classification evaluation

### Production
- Real-time review sentiment detection
- Batch processing of reviews
- Integration into review platforms
- Customer feedback analysis

---

## 📈 Performance Characteristics

### Typical Results on IMDb Data
- **Accuracy**: 85-89%
- **F1-Score**: 85-89%
- **ROC-AUC**: 93-97%
- **Training Time**: 30-60 seconds (10K reviews)
- **Prediction Time**: <100ms per review

### Scalability
- Handles 10K-100K reviews comfortably
- For larger datasets (>1M), consider:
  - Reducing max_features
  - Using sampling
  - Distributed processing (Spark)

---

## 🔄 Workflow Example

```python
from imdb_sentiment_analysis import main

# 1. Run complete pipeline
df, results, metrics, vectorizer, figures = main('imdb_reviews.csv')

# 2. Check best model performance
print(metrics)

# 3. Make predictions on new review
new_review = "Best movie ever!"
processed = vectorizer.transform([new_review])
prediction = results['Naive Bayes']['model'].predict(processed)
print(f"Sentiment: {'Positive' if prediction[0] == 1 else 'Negative'}")

# 4. Analyze feature importance
positive_words, negative_words = extract_important_words(
    results['Naive Bayes']['model'], vectorizer
)
print(f"Top positive words: {positive_words['words'][:5]}")
```

---

## 🛠️ Customization

### Adjust Preprocessing
```python
# Keep specific words
preprocessor.stop_words.discard('not')

# Add custom stopwords
preprocessor.stop_words.add('movie')
```

### Modify Vectorizer Parameters
```python
extract_features(
    X_train, X_test,
    method='tfidf',
    max_features=3000,      # More features = better but slower
    ngram_range=(1, 3)      # Include trigrams
)
```

### Change Model Parameters
```python
# Naive Bayes smoothing
MultinomialNB(alpha=0.5)

# Logistic Regression regularization
LogisticRegression(C=0.5, max_iter=2000, class_weight='balanced')
```

---

## 🐛 Troubleshooting

### "Module not found" Error
```bash
# Activate virtual environment
source sentiment_env/bin/activate  # macOS/Linux
sentiment_env\Scripts\activate      # Windows

# Install dependencies
pip install -r requirements.txt
```

### Poor Model Performance
1. Check data quality (duplicates, noise)
2. Verify data is balanced
3. Try different preprocessing parameters
4. Increase training data size
5. Use different feature extraction method

### Slow Execution
1. Reduce max_features in TfidfVectorizer
2. Use smaller dataset for testing
3. Run on faster machine with more RAM
4. Use sparse matrix operations efficiently

**See INSTALLATION_GUIDE.md for detailed troubleshooting**

---

## 📊 Visualization Examples

The pipeline generates 6 high-quality PNG visualizations:

**1. Sentiment Distribution**
- Shows positive/negative review counts
- Identifies class imbalance

**2. Model Comparison**
- Compares Accuracy, Precision, Recall, F1, ROC-AUC
- Helps select best model

**3-4. Important Words**
- Top 15 words for each sentiment
- Model-specific feature importance
- Separate plots for Naive Bayes and Logistic Regression

**5. Word Frequency**
- Most common words in positive reviews
- Most common words in negative reviews
- Linguistic pattern analysis

**6. Confusion Matrices**
- True Positives, False Positives
- True Negatives, False Negatives
- Side-by-side model comparison

---

## 📚 Learning Resources

### Related Topics
- [Sentiment Analysis (Wikipedia)](https://en.wikipedia.org/wiki/Sentiment_analysis)
- [Text Classification (scikit-learn)](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction)
- [Naive Bayes Classifier](https://en.wikipedia.org/wiki/Naive_Bayes_classifier)
- [Logistic Regression](https://en.wikipedia.org/wiki/Logistic_regression)
- [TF-IDF (Wikipedia)](https://en.wikipedia.org/wiki/Tf%E2%80%93idf)

### Recommended Courses
- Andrew Ng's Machine Learning Course
- Stanford CS224N: NLP with Deep Learning
- Fast.ai: Practical Deep Learning for Coders

### Papers
- "Sentiment Analysis and Opinion Mining" by Pang and Lee
- "A Unified Architecture for Natural Language Processing"
- "Thumbs up? Sentiment Classification using Machine Learning Techniques"

---

## 🤝 Contributing

Want to improve this project? Consider:
- Adding deep learning models (BERT, GPT)
- Implementing cross-validation
- Adding more visualization types
- Supporting multi-class classification
- Optimizing for larger datasets
- Adding web API interface

---

## 📝 License

This project is provided as-is for educational and research purposes.

---

## 👤 About

**Project**: IMDb Sentiment Analysis Pipeline
**Type**: End-to-End Machine Learning Project
**Dataset**: Kaggle IMDb Movie Reviews
**Models**: Naive Bayes + Logistic Regression
**Language**: Python 3.7+
**Version**: 1.0 (February 2026)

---

## ❓ FAQ

**Q: Can I use this on other text datasets?**
A: Yes! Simply prepare your data as a CSV with 'sentiment' and 'review' columns.

**Q: What if my classes are imbalanced?**
A: Use `class_weight='balanced'` in LogisticRegression or adjust min_df/max_df.

**Q: How do I deploy this in production?**
A: Save the model with joblib, wrap in Flask/FastAPI, containerize with Docker.

**Q: Can I improve accuracy further?**
A: Try ensemble methods, deep learning (BERT), or collect more training data.

**Q: Is GPU acceleration supported?**
A: Current implementation uses CPU. For GPU, use frameworks like PyTorch or TensorFlow.

---

## 📞 Support

For issues:
1. Check INSTALLATION_GUIDE.md troubleshooting section
2. Review SENTIMENT_ANALYSIS_GUIDE.md FAQ
3. Examine example code in quick_start_examples.py
4. Check Kaggle dataset page for data format questions

---

## 🔗 Quick Links

| Resource | Link |
|----------|------|
| Installation Guide | `INSTALLATION_GUIDE.md` |
| Technical Documentation | `SENTIMENT_ANALYSIS_GUIDE.md` |
| Code Examples | `quick_start_examples.py` |
| Source Code | `imdb_sentiment_analysis.py` |
| Dependencies | `requirements.txt` |
| Kaggle Dataset | https://www.kaggle.com/datasets/krystalliu152/imbd-movie-reviewnlp |

---

## 🎉 Getting Started

1. **Install**: Follow `INSTALLATION_GUIDE.md`
2. **Run**: Execute `python imdb_sentiment_analysis.py`
3. **Explore**: Check generated visualizations
4. **Customize**: Modify parameters in the code
5. **Learn**: Read `SENTIMENT_ANALYSIS_GUIDE.md` for details

**Total setup time: ~5-10 minutes**

---

**Ready to start? Let's analyze sentiment! 🚀**

For detailed setup instructions, see: **INSTALLATION_GUIDE.md**

For technical documentation, see: **SENTIMENT_ANALYSIS_GUIDE.md**

For code examples, see: **quick_start_examples.py**
