# IKN Twitter Sentiment Classification

This project processes Indonesian-language Twitter posts containing the query `ikn lang:id`, assigns sentiment labels with a pretrained Indonesian RoBERTa sentiment classifier, and trains classical classifiers on the resulting labels.

The saved notebooks contain two related workflows. One notebook covers collection, preprocessing, automatic labeling, TF-IDF preparation, Random Forest, and XGBoost. The second runs a separate TF-IDF + Logistic Regression experiment on a prepared CSV.

The target classes are:

| Encoded label | Class |
|---:|---|
| 0 | negative |
| 1 | neutral |
| 2 | positive |

The labels are not human annotations. They are predictions produced by `w11wo/indonesian-roberta-base-sentiment-classifier`. The model card states that this classifier was fine-tuned on the IndoNLU SmSA sentiment dataset and warns that biases from the pretrained model and SmSA can carry into its predictions. The model used by the notebook is documented at https://huggingface.co/w11wo/indonesian-roberta-base-sentiment-classifier.

That distinction changes what the downstream metrics mean. Random Forest, XGBoost, and Logistic Regression are evaluated against RoBERTa-generated labels, so their scores measure agreement with those pseudo-labels under the notebook's evaluation setup. They do not measure accuracy against independently verified human sentiment labels.

## Data flow recorded in the notebooks

The collection notebook uses `tweet-harvest@2.6.1` with:

```text
search query: ikn lang:id
tab: LATEST
per-run limit shown in the notebook: 800
```

Seven CSV batches named `ikn.csv` through `ikn-7.csv` are combined. After exact-row duplicate removal, the notebook reports 2,407 rows and 15 columns. The saved output includes account-linked fields such as Twitter usernames, tweet identifiers, conversation identifiers, timestamps, and full post text.

The preprocessing sequence is:

```text
raw tweet text
→ special-character cleaning
→ lowercase conversion
→ tokenization
→ Indonesian stopword removal
→ manual slang/abbreviation normalization
→ Sastrawi stemming
→ final_text
→ RoBERTa sentiment label
```

The manual normalization dictionary contains project-specific replacements. Examples include abbreviations, colloquial forms, names, and informal expressions. These substitutions are assumptions written into the code. The notebooks contain no experiment comparing classification behavior with and without the normalization table, so its effect is not established.

The preprocessing also removes stopwords and applies stemming before the RoBERTa model generates the sentiment labels. The RoBERTa model card documents the model as a text classifier, but the project does not test whether this additional preprocessing preserves or degrades the information the pretrained tokenizer/model would otherwise use. The resulting labels therefore depend on both the pretrained classifier and the project's preprocessing decisions.

## Label distribution

The automatically labeled 2,407-row dataset is reported as:

| Class | Count | Share |
|---|---:|---:|
| Neutral | 971 | 40.34% |
| Negative | 817 | 33.94% |
| Positive | 619 | 25.72% |

The 80:20 stratified split shown in the model-comparison notebook produces:

| Class | Training | Validation |
|---|---:|---:|
| Neutral | 777 | 194 |
| Negative | 653 | 164 |
| Positive | 495 | 124 |

These counts come from notebook output. They describe the RoBERTa-generated labels, not a manually verified sentiment distribution of public opinion about IKN.

## Feature representation and resampling

The notebooks use TF-IDF representations for the classical models.

A TF-IDF term weight can be written as:

```math
\operatorname{tfidf}(t,d)
=
\operatorname{tf}(t,d)
\times
\operatorname{idf}(t)
```

where \(t\) is a term and \(d\) is a document. Scikit-learn documents `TfidfVectorizer` as converting raw documents to a matrix of TF-IDF features: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html.

The Logistic Regression notebook fits TF-IDF only on the training text and transforms the held-out text with that fitted vectorizer. Its configuration uses NLTK tokenization, Indonesian stopwords, 1- to 3-grams, and at most 20,000 features.

SMOTE is then applied only to the transformed training matrix in that notebook:

```text
training text
→ fit TF-IDF
→ transform training data
→ SMOTE on training features
→ model fitting
```

`SMOTE` synthesizes minority-class samples from neighboring observations; the imbalanced-learn implementation is documented at https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html.

There is still a validation problem during Logistic Regression tuning. SMOTE is run once before `GridSearchCV`. The five CV folds are therefore created after synthetic samples have already been generated from the complete resampled training set. Synthetic observations derived from one original training observation can enter a different CV fold from related samples. A cleaner design would put resampling inside an imbalanced-learn pipeline so SMOTE is fitted separately within each training fold.

The larger notebook is less internally consistent. It contains an 80:20 stratified split and separate TF-IDF code, but the later Random Forest and XGBoost cells train on variables named `X_train_smote` and `y_train_smote` and predict on `X_test`. Those variables are not defined anywhere in the saved notebook source. The recorded outputs therefore depended on notebook state or cells that are no longer present. That notebook cannot reproduce its final model results from a clean runtime as saved.

It also contains a heading written as `LTSM`, but no LSTM model implementation follows it. The saved project does not contain an LSTM experiment.

## Recorded model results

### Logistic Regression

The Logistic Regression notebook uses:

```text
test size: 10%
random_state: 42
TF-IDF: 1-3 grams, max_features=20,000
SMOTE: random_state=42
GridSearchCV: 5 folds
C: 0.1, 1, 10
solver: liblinear, saga
scoring: accuracy
```

The held-out set contains 241 observations. The notebook records:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Negative | 0.63 | 0.67 | 0.65 | 88 |
| Neutral | 0.77 | 0.71 | 0.74 | 96 |
| Positive | 0.72 | 0.75 | 0.74 | 57 |
| Macro average | 0.71 | 0.71 | 0.71 | 241 |
| Weighted average | 0.71 | 0.71 | 0.71 | 241 |

Recorded accuracy: **70.54%**.

### Random Forest

The model-comparison notebook records a 482-row held-out set:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Negative | 0.68 | 0.79 | 0.73 | 164 |
| Neutral | 0.73 | 0.75 | 0.74 | 194 |
| Positive | 0.84 | 0.62 | 0.71 | 124 |
| Macro average | 0.75 | 0.72 | 0.73 | 482 |
| Weighted average | 0.74 | 0.73 | 0.73 | 482 |

Recorded held-out accuracy: **0.73**.

`RandomizedSearchCV` tests 20 sampled configurations from:

```text
n_estimators: 100, 200, 300
max_depth: None, 10, 20, 30
min_samples_split: 2, 5, 10
min_samples_leaf: 1, 2, 4
cv: 5
scoring: accuracy
```

The reported CV score for the selected parameter set is 0.75. The notebook then reports 0.73 again on its held-out data. The selected parameters are:

```text
n_estimators=100
max_depth=None
min_samples_split=2
min_samples_leaf=1
```

Because the variables used to generate this result are not defined in the saved source, these numbers are historical notebook outputs, not a reproducible experiment from the current file.

### XGBoost

The notebook records:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Negative | 0.73 | 0.65 | 0.69 | 164 |
| Neutral | 0.66 | 0.75 | 0.71 | 194 |
| Positive | 0.71 | 0.67 | 0.69 | 124 |
| Macro average | 0.70 | 0.69 | 0.69 | 482 |
| Weighted average | 0.70 | 0.70 | 0.69 | 482 |

Recorded accuracy: **0.70**.

The XGBoost cell uses `objective='multi:softmax'`, `num_class=3`, `random_state=42`, and `eval_metric='mlogloss'`. The saved output also reports that `use_label_encoder` is ignored by the installed XGBoost version.

The Random Forest result is numerically higher than the XGBoost result on the recorded held-out data, but the broken variable provenance in the saved notebook prevents treating this as a clean, reproducible model comparison.

## What the metrics do and do not establish

For multiclass classification, class-specific precision and recall are:

```math
\operatorname{Precision}_c
=
\frac{TP_c}{TP_c+FP_c}
```

```math
\operatorname{Recall}_c
=
\frac{TP_c}{TP_c+FN_c}
```

and:

```math
F1_c
=
2
\frac{\operatorname{Precision}_c\operatorname{Recall}_c}
{\operatorname{Precision}_c+\operatorname{Recall}_c}.
```

Accuracy is:

```math
\operatorname{Accuracy}
=
\frac{\text{number of correct predictions}}
{\text{number of evaluated observations}}.
```

The class-wise results matter because the pseudo-label distribution is not exactly balanced. For example, the recorded Random Forest recall is 0.62 for positive posts while its negative recall is 0.79. A single accuracy value hides that difference.

None of these metrics answer whether the original RoBERTa labels are correct. There is no independently annotated test set, annotation protocol, inter-annotator agreement measurement, or manual error audit in the uploaded notebooks.

The pipeline is also circular if interpreted as discovering sentiment truth: a pretrained classifier creates the target labels, then other classifiers are scored on their ability to reproduce those generated labels. The project can be documented as **pseudo-label distillation/classifier agreement**, or as an exploratory automated sentiment pipeline. It should not be documented as a validated measurement of public sentiment without human-labeled evaluation data.

## Reproducibility and privacy

The project is not reproducible from the two notebooks alone.

The notebooks depend on local Google Drive files such as:

```text
dataset_ikn_labeled.csv
filtered_dataset.csv
twitter_training.csv
twitter_validation.csv
text.csv
```

Those files were not provided with this repository package. The larger notebook also depends on missing in-memory variables in its final modeling cells.

The crawling cell expects a Twitter authentication token. Do not commit a real token. The notebook currently uses a placeholder.

Raw notebook output exposes Twitter usernames, account-linked identifiers, post identifiers, timestamps, and post text. Those outputs should be reviewed before a public push. The source notebooks should not be assumed safe for public release simply because no API credential is embedded.

## Environment

Python dependencies used across the notebooks are listed in `requirements.txt`.

The collection step additionally installs Node.js and invokes:

```text
tweet-harvest@2.6.1
```

through `npx`.

The model-labeling stage downloads:

```text
w11wo/indonesian-roberta-base-sentiment-classifier
```

through Hugging Face Transformers.

## References

- Hugging Face model card: `w11wo/indonesian-roberta-base-sentiment-classifier`. https://huggingface.co/w11wo/indonesian-roberta-base-sentiment-classifier
- Scikit-learn. `TfidfVectorizer`. https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
- Scikit-learn. `LogisticRegression`. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
- Scikit-learn. `RandomForestClassifier`. https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
- Imbalanced-learn. `SMOTE`. https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html
- XGBoost Python API. https://xgboost.readthedocs.io/en/stable/python/python_api.html
