# looks at test comments that both TF-IDF and the BiLSTM get completely wrong,
# meaning neither model predicts any of the correct labels.
# run tfidf_learning_curve.py and bilstm_rerun.py first so the predictions are in results/
from collections import Counter
import numpy as np
from utils import EMOTIONS, RESULTS_DIR, load_split, multi_hot

def label_names(row):
    names = []
    for label in range(len(EMOTIONS)):
        if row[label] == 1:
            names.append(EMOTIONS[label])
    if len(names) == 0:
        return "none"
    return ", ".join(names)

test = load_split("test")
correct = multi_hot(test)
tfidf_predictions = np.load(RESULTS_DIR / "tfidf_test_predictions.npy")
bilstm_probabilities = np.load(RESULTS_DIR / "bilstm_test_probabilities.npy")
bilstm_threshold = float(np.load(RESULTS_DIR / "bilstm_threshold.npy"))
bilstm_predictions = (bilstm_probabilities >= bilstm_threshold).astype(int)

# a comment is completely missed if the model gets none of its correct labels
tfidf_missed = 0
bilstm_missed = 0
both_missed = []
for row in range(len(test)):
    tfidf_hits = (tfidf_predictions[row] * correct[row]).sum()
    bilstm_hits = (bilstm_predictions[row] * correct[row]).sum()
    if tfidf_hits == 0:
        tfidf_missed += 1
    if bilstm_hits == 0:
        bilstm_missed += 1
    if tfidf_hits == 0 and bilstm_hits == 0:
        both_missed.append(row)
print("test comments:", len(test))
print("completely missed by TF-IDF:", tfidf_missed)
print("completely missed by BiLSTM:", bilstm_missed)
print("completely missed by both:", len(both_missed))

# count which correct label turns into which predicted label (only labels both models predicted)
mistakes = Counter()
for row in both_missed:
    for correct_label in range(len(EMOTIONS)):
        if correct[row][correct_label] == 0:
            continue
        for predicted_label in range(len(EMOTIONS)):
            if tfidf_predictions[row][predicted_label] == 1 and bilstm_predictions[row][predicted_label] == 1:
                mistakes[(EMOTIONS[correct_label], EMOTIONS[predicted_label])] += 1
print()
print("most common mistakes (correct label -> predicted label):")
for pair, count in mistakes.most_common(8):
    print(pair, count)

# some random examples to read through
print()
print("examples:")
generator = np.random.default_rng(0)
examples = generator.choice(both_missed, 10, replace=False)
for row in examples:
    print("correct:", label_names(correct[row]))
    print("tfidf:", label_names(tfidf_predictions[row]))
    print("bilstm:", label_names(bilstm_predictions[row]))
    print("text:", test["text"][row])
    print()
