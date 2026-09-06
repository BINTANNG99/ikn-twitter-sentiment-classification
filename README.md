# IKN Sentiment Analysis
Sentiment classification of Indonesian-language text related to Indonesia's new capital city (IKN) using TF-IDF, SMOTE, and Logistic Regression.

## Situation
Public discussion surrounding Indonesia's new capital city (IKN) contains a variety of positive, negative, and neutral opinions. Sentiment analysis can be used to classify these textual opinions and identify patterns in public sentiment.

## Task
The objective of this project was to build a machine learning pipeline for classifying Indonesian-language text into three sentiment categories:
- Positive
- Negative
- Neutral

## Action
The analysis included:
- Cleaning and normalizing Indonesian text.
- Removing numbers and punctuation.
- Removing Indonesian stopwords using NLTK.
- Applying stemming using Sastrawi.
- Visualizing frequently occurring words using WordCloud.
- Transforming text into TF-IDF features with unigram, bigram, and trigram representations.
- Encoding sentiment labels using LabelEncoder.
- Applying SMOTE to address class imbalance.
- Training a Logistic Regression classifier.
- Performing hyperparameter tuning using GridSearchCV.
- Evaluating predictions using accuracy, classification report, and confusion matrix.

## Result
The original experiment produced model evaluation results and visualizations that remain embedded in the notebook.
The original dataset is no longer available, so the experiment cannot currently be reproduced from this repository alone.
This repository preserves the original analysis and machine learning workflow.

## Tech Stack
- Python
- Pandas
- NumPy
- NLTK
- Sastrawi
- Scikit-learn
- Imbalanced-learn
- Matplotlib
- Seaborn
- WordCloud

## Repository Structure
```text
IKN-Sentiment-Analysis/
│
├── notebooks/
│   └── ikn_sentiment.ipynb
│
├── .gitignore
├── README.md
└── requirements.txt
```