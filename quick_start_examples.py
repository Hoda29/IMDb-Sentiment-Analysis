"""
Quick Start Example: IMDb Sentiment Analysis
This script demonstrates how to run the sentiment analysis pipeline
with different configurations and use cases.
"""

from imdb_sentiment_analysis import main
import pandas as pd

# ============================================================================
# EXAMPLE 1: Run with default sample data
# ============================================================================
print("=" * 80)
print("EXAMPLE 1: Running with Sample Data")
print("=" * 80)

df, results, metrics, vectorizer, figures = main()

print("\n✓ Pipeline completed successfully!")
print(f"  - Processed {len(df)} reviews")
print(f"  - Best model F1-Score: {metrics['F1-Score'].max():.4f}")


# ============================================================================
# EXAMPLE 2: Run with your own CSV file
# ============================================================================
print("\n" + "=" * 80)
print("EXAMPLE 2: Using Your Own Data")
print("=" * 80)
print("""
To use your own IMDb review data:

1. Download from: https://www.kaggle.com/datasets/krystalliu152/imbd-movie-reviewnlp
2. Extract the CSV file
3. Ensure it has columns: 'sentiment' and 'review'
4. Run:

    df, results, metrics, vectorizer, figures = main('path_to_your_file.csv')

Example:
    df, results, metrics, vectorizer, figures = main('imdb_reviews.csv')
""")


# ============================================================================
# EXAMPLE 3: Custom data analysis
# ============================================================================
print("\n" + "=" * 80)
print("EXAMPLE 3: Custom Data Analysis")
print("=" * 80)

# Access the trained models
nb_model = results['Naive Bayes']['model']
lr_model = results['Logistic Regression']['model']

print("\nNaive Bayes Model:")
print(f"  Classes: {nb_model.classes_}")
print(f"  Feature shape: {nb_model.feature_log_prob_.shape}")

print("\nLogistic Regression Model:")
print(f"  Classes: {lr_model.classes_}")
print(f"  Coefficients shape: {lr_model.coef_.shape}")


# ============================================================================
# EXAMPLE 4: Make predictions on new reviews
# ============================================================================
print("\n" + "=" * 80)
print("EXAMPLE 4: Predicting Sentiment of New Reviews")
print("=" * 80)

from imdb_sentiment_analysis import TextPreprocessor
from sklearn.feature_extraction.text import TfidfVectorizer

# Sample new reviews to test
new_reviews = [
    "This movie was absolutely fantastic! Best film I've ever seen!",
    "Terrible waste of time. Horrible plot and bad acting.",
    "Amazing cinematography and great performances.",
    "Boring and forgettable. Very disappointing.",
]

# Preprocess new reviews
preprocessor = TextPreprocessor()
processed_new_reviews = []
for review in new_reviews:
    cleaned = preprocessor.clean_text(review)
    processed = preprocessor.remove_stopwords(cleaned)
    processed_new_reviews.append(processed)

# Vectorize using the trained vectorizer
new_reviews_vec = vectorizer.transform(processed_new_reviews)

# Make predictions with both models
print("\nSentiment Predictions:")
print("-" * 80)

for idx, (original, processed) in enumerate(zip(new_reviews, processed_new_reviews)):
    nb_pred = results['Naive Bayes']['model'].predict(new_reviews_vec[idx])[0]
    nb_proba = results['Naive Bayes']['model'].predict_proba(new_reviews_vec[idx])[0]
    
    lr_pred = results['Logistic Regression']['model'].predict(new_reviews_vec[idx])[0]
    lr_proba = results['Logistic Regression']['model'].predict_proba(new_reviews_vec[idx])[0]
    
    sentiment_nb = "Positive" if nb_pred == 1 else "Negative"
    sentiment_lr = "Positive" if lr_pred == 1 else "Negative"
    
    print(f"\nReview {idx + 1}: {original[:60]}...")
    print(f"  Naive Bayes:")
    print(f"    - Prediction: {sentiment_nb}")
    print(f"    - Confidence (Positive): {nb_proba[1]:.2%}")
    print(f"    - Confidence (Negative): {nb_proba[0]:.2%}")
    print(f"  Logistic Regression:")
    print(f"    - Prediction: {sentiment_lr}")
    print(f"    - Confidence (Positive): {lr_proba[1]:.2%}")
    print(f"    - Confidence (Negative): {lr_proba[0]:.2%}")


# ============================================================================
# EXAMPLE 5: Examine feature importance
# ============================================================================
print("\n" + "=" * 80)
print("EXAMPLE 5: Feature Importance Analysis")
print("=" * 80)

from imdb_sentiment_analysis import extract_important_words
import numpy as np

# Extract important features for Naive Bayes
nb_positive_words, nb_negative_words = extract_important_words(
    results['Naive Bayes']['model'],
    vectorizer,
    top_n=10
)

print("\nNaive Bayes - Top 10 Most Positive Indicators:")
for word, score in zip(nb_positive_words['words'], nb_positive_words['scores']):
    print(f"  {word:20s} (Score: {score:8.4f})")

print("\nNaive Bayes - Top 10 Most Negative Indicators:")
for word, score in zip(nb_negative_words['words'], nb_negative_words['scores']):
    print(f"  {word:20s} (Score: {score:8.4f})")

# Extract important features for Logistic Regression
lr_positive_words, lr_negative_words = extract_important_words(
    results['Logistic Regression']['model'],
    vectorizer,
    top_n=10
)

print("\nLogistic Regression - Top 10 Most Positive Indicators:")
for word, score in zip(lr_positive_words['words'], lr_positive_words['scores']):
    print(f"  {word:20s} (Score: {score:8.4f})")

print("\nLogistic Regression - Top 10 Most Negative Indicators:")
for word, score in zip(lr_negative_words['words'], lr_negative_words['scores']):
    print(f"  {word:20s} (Score: {score:8.4f})")


# ============================================================================
# EXAMPLE 6: Model comparison and selection
# ============================================================================
print("\n" + "=" * 80)
print("EXAMPLE 6: Model Comparison")
print("=" * 80)

print("\nPerformance Metrics Comparison:")
print(metrics.to_string(index=False))

# Find best model by different criteria
print("\nBest Model Selection:")
print(f"  By Accuracy: {metrics.loc[metrics['Accuracy'].idxmax(), 'Model']}")
print(f"  By Precision: {metrics.loc[metrics['Precision'].idxmax(), 'Model']}")
print(f"  By Recall: {metrics.loc[metrics['Recall'].idxmax(), 'Model']}")
print(f"  By F1-Score: {metrics.loc[metrics['F1-Score'].idxmax(), 'Model']}")
print(f"  By ROC-AUC: {metrics.loc[metrics['ROC-AUC'].idxmax(), 'Model']}")


# ============================================================================
# EXAMPLE 7: Save models for later use
# ============================================================================
print("\n" + "=" * 80)
print("EXAMPLE 7: Saving Models for Production")
print("=" * 80)

import joblib

print("\nTo save trained models for later use:")
print("""
import joblib

# Save the Naive Bayes model
joblib.dump(nb_model, 'naive_bayes_model.pkl')
joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')

# Load the model later
loaded_model = joblib.load('naive_bayes_model.pkl')
loaded_vectorizer = joblib.load('tfidf_vectorizer.pkl')

# Make predictions
new_review = "This movie was great!"
preprocessed = vectorizer.transform([new_review])
prediction = loaded_model.predict(preprocessed)
""")


# ============================================================================
# EXAMPLE 8: Exploratory Data Analysis
# ============================================================================
print("\n" + "=" * 80)
print("EXAMPLE 8: Dataset Exploration")
print("=" * 80)

print("\nDataset Statistics:")
print(f"  Total reviews: {len(df)}")
print(f"  Positive reviews: {(df['sentiment'] == 'positive').sum()}")
print(f"  Negative reviews: {(df['sentiment'] == 'negative').sum()}")

# Review length statistics
df['review_length'] = df['review'].str.len()
df['word_count'] = df['review'].str.split().str.len()

print(f"\nReview Length Statistics:")
print(f"  Average characters: {df['review_length'].mean():.0f}")
print(f"  Max characters: {df['review_length'].max()}")
print(f"  Min characters: {df['review_length'].min()}")

print(f"\nWord Count Statistics:")
print(f"  Average words: {df['word_count'].mean():.1f}")
print(f"  Max words: {df['word_count'].max()}")
print(f"  Min words: {df['word_count'].min()}")

print(f"\nReview Length by Sentiment:")
print(df.groupby('sentiment')['review_length'].describe())


# ============================================================================
# EXAMPLE 9: Advanced usage - custom preprocessing
# ============================================================================
print("\n" + "=" * 80)
print("EXAMPLE 9: Custom Preprocessing Pipeline")
print("=" * 80)

print("""
To customize the preprocessing:

from imdb_sentiment_analysis import TextPreprocessor
from nltk.corpus import stopwords

# Create preprocessor with custom stopwords
preprocessor = TextPreprocessor()

# Remove specific stopwords (e.g., keep "not" for negation)
preprocessor.stop_words.discard('not')
preprocessor.stop_words.discard('no')

# Apply custom preprocessing
text = "This movie is not bad at all!"
cleaned = preprocessor.clean_text(text)
processed = preprocessor.remove_stopwords(cleaned)
print(processed)  # Output: "movie bad"

# Now the negative modifier "not" is preserved as a bigram: "not bad"
""")


# ============================================================================
# EXAMPLE 10: Batch prediction on multiple reviews
# ============================================================================
print("\n" + "=" * 80)
print("EXAMPLE 10: Batch Processing")
print("=" * 80)

def batch_predict(reviews, model, vectorizer, preprocessor):
    """
    Predict sentiment for multiple reviews at once
    
    Args:
        reviews: List of review texts
        model: Trained classification model
        vectorizer: Fitted TF-IDF vectorizer
        preprocessor: TextPreprocessor instance
    
    Returns:
        DataFrame with reviews, predictions, and confidence scores
    """
    # Preprocess reviews
    processed = []
    for review in reviews:
        cleaned = preprocessor.clean_text(review)
        cleaned = preprocessor.remove_stopwords(cleaned)
        processed.append(cleaned)
    
    # Vectorize
    X = vectorizer.transform(processed)
    
    # Predict
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    
    # Create results DataFrame
    results_df = pd.DataFrame({
        'review': reviews,
        'sentiment_prediction': ['Positive' if p == 1 else 'Negative' for p in predictions],
        'confidence': [max(p) for p in probabilities]
    })
    
    return results_df

# Example: Batch predict on test reviews
test_reviews = [
    "Absolutely amazing film, highly recommend!",
    "Completely terrible, could not finish it.",
    "Not bad, but could have been better.",
]

batch_results = batch_predict(
    test_reviews,
    results['Naive Bayes']['model'],
    vectorizer,
    preprocessor
)

print("\nBatch Prediction Results:")
print(batch_results.to_string(index=False))


print("\n" + "=" * 80)
print("All examples completed!")
print("=" * 80)
print("\nFor more information, see: SENTIMENT_ANALYSIS_GUIDE.md")
