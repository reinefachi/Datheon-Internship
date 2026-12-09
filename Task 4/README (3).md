# Task 4: NLP Sentiment Classification on Customer Reviews

## Overview

This project develops a Natural Language Processing (NLP) classifier to identify whether a customer review expresses positive or negative sentiment. It preprocesses raw text, converts reviews into numerical TF-IDF features, and trains a Multinomial Naive Bayes classifier.

## Problem statement

Construct an NLP text classifier using customer product or movie reviews. Clean and tokenise the review text, transform it into a numerical TF-IDF feature matrix, and train a model to classify review polarity as positive or negative.

## Objectives

- Load a labelled customer-review dataset.
- Inspect review text and sentiment labels.
- Clean and preprocess the text.
- Convert text into numerical features using TF-IDF.
- Train a Multinomial Naive Bayes classifier.
- Optionally compare its performance with Logistic Regression, as suggested in the technical approach.
- Evaluate classification performance.
- Create a `predict_sentiment()` function for testing custom review phrases.

## Dataset

**Dataset:** A labelled product-review sentiment dataset.

The dataset should contain a text field with the review and a label indicating sentiment. C

## Methodology

1. **Load the data:** Read the review dataset and inspect sample records, text columns, labels, and missing values.
2. **Prepare labels:** Ensure the sentiment labels are consistently represented as positive and negative.
3. **Clean the text:** Convert text to lowercase and remove HTML tags, unnecessary punctuation, and unwanted symbols.
4. **Tokenise and normalise:** Split text into tokens. Remove stopwords where appropriate and apply lemmatisation if used.
5. **Split the data:** Create training and test sets, preferably using stratification to preserve sentiment proportions.
6. **Vectorise:** Use `TfidfVectorizer(max_features=5000)` to transform the training reviews into TF-IDF features. Fit the vectoriser on training text only, then transform test text.
7. **Train the classifier:** Fit a Multinomial Naive Bayes model using the training TF-IDF matrix.
8. **Optional comparison:** Train Logistic Regression as an additional model if following the suggested technical approach, and compare the results.
9. **Evaluate:** Report accuracy and other suitable classification metrics, such as precision, recall, F1-score, and a confusion matrix.
10. **Test custom input:** Build a `predict_sentiment()` function that accepts a new review, applies the same text cleaning and fitted TF-IDF transformation, and returns the predicted sentiment.

## Text-processing techniques

- **Lowercasing:** Converts text to a consistent case.
- **HTML removal:** Removes markup that is not useful for sentiment classification.
- **Punctuation cleaning:** Removes or normalises punctuation and unwanted characters.
- **Tokenisation:** Splits a review into individual words or tokens.
- **Stopword removal:** Removes common words that may contribute little to classification. Consider whether negation words such as “not” should be retained because they can change sentiment.
- **Lemmatisation:** Reduces words to their base dictionary form.
- **TF-IDF:** Represents text numerically by weighting terms according to their importance within a document and across the corpus.

## Model

**Multinomial Naive Bayes** is a probabilistic classifier commonly used with non-negative word-count or TF-IDF features. It estimates the probability of a sentiment class from the features in a review.

## Evaluation metrics

- **Accuracy:** Percentage of reviews classified correctly.
- **Precision:** Proportion of predicted examples of a sentiment class that are correct.
- **Recall:** Proportion of actual examples of a sentiment class correctly identified.
- **F1-score:** Harmonic mean of precision and recall.
- **Confusion matrix:** Shows correct and incorrect predictions for each sentiment class.

## Tools and libraries

- Python
- pandas and NumPy
- scikit-learn (`TfidfVectorizer`, `MultinomialNB`, and evaluation metrics)
- NLTK or spaCy for optional tokenisation, stopword removal, and lemmatisation
- Regular expressions (`re`) for text cleaning
- Matplotlib and Seaborn for visualisation
- Jupyter Notebook
