# learning curve for TF-IDF + logistic regression
# uses the best settings from notebook 01 (unigrams + bigrams, C=2) and trains on 10/25/50/100% of the
# training data. the data is shuffled with random_state=42 like in the BiLSTM notebook so the two curves
# can be compared. also saves the test predictions for error_analysis.py
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from utils import RESULTS_DIR, load_split, multi_hot

train = load_split("train")
dev = load_split("dev")
test = load_split("test")
dev_labels = multi_hot(dev)
test_labels = multi_hot(test)

def train_tfidf(df):
    vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    features = vectorizer.fit_transform(df["text"])
    model = OneVsRestClassifier(LogisticRegression(C=2, class_weight="balanced", solver="liblinear", max_iter=1000))
    model.fit(features, multi_hot(df))
    return vectorizer, model

# full training set first, this should match notebook 01
start = time.time()
vectorizer, model = train_tfidf(train)
print("training time:", round(time.time() - start, 1), "seconds")
print("vocabulary size:", len(vectorizer.vocabulary_))

dev_predictions = model.predict(vectorizer.transform(dev["text"]))
test_predictions = model.predict(vectorizer.transform(test["text"]))
print("dev macro-F1:", round(f1_score(dev_labels, dev_predictions, average="macro", zero_division=0), 3))
print("test macro-F1:", round(f1_score(test_labels, test_predictions, average="macro", zero_division=0), 3))
print("test micro-F1:", round(f1_score(test_labels, test_predictions, average="micro", zero_division=0), 3))
print("test macro precision:", round(precision_score(test_labels, test_predictions, average="macro", zero_division=0), 3))
print("test macro recall:", round(recall_score(test_labels, test_predictions, average="macro", zero_division=0), 3))

RESULTS_DIR.mkdir(exist_ok=True)
np.save(RESULTS_DIR / "tfidf_test_predictions.npy", test_predictions)

# smaller subsets for the learning curve
shuffled = train.sample(frac=1, random_state=42)
for fraction in [0.1, 0.25, 0.5]:
    size = round(len(train) * fraction)
    subset = shuffled.iloc[:size]
    subset_vectorizer, subset_model = train_tfidf(subset)
    subset_predictions = subset_model.predict(subset_vectorizer.transform(dev["text"]))
    score = f1_score(dev_labels, subset_predictions, average="macro", zero_division=0)
    print(f"{fraction} of training data ({size} comments): dev macro-F1 = {round(score, 4)}")
