# times how long each model takes to label the whole test set, all on the same computer
# (the notebooks were timed on different machines). the neural models don't need trained weights for
# this because the speed doesn't depend on the weights. each time is the median of 3 runs.
import re
import time
from collections import Counter
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from utils import load_split, multi_hot

train = load_split("train")
test = load_split("test")

def count_parameters(model):
    total = 0
    for parameter in model.parameters():
        total += parameter.numel()
    return total

# TF-IDF + logistic regression with the settings from notebook 01
vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
tfidf_model = OneVsRestClassifier(LogisticRegression(C=2, class_weight="balanced", solver="liblinear", max_iter=1000))
tfidf_model.fit(vectorizer.fit_transform(train["text"]), multi_hot(train))

# run it 3 times and take the middle time
times = []
for run in range(3):
    start = time.perf_counter()
    tfidf_model.predict(vectorizer.transform(test["text"]))
    times.append(time.perf_counter() - start)
times.sort()
print("TF-IDF:", round(times[1], 2), "seconds")

# BiLSTM with the same tokenizer and architecture as the selected model in notebook 02
def tokenize(text):
    return re.findall(r"\w+(?:'\w+)?|[^\w\s]", text.lower())[:128]

class BiLSTM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, 96, padding_idx=0)
        self.lstm = nn.LSTM(96, 64, batch_first=True, bidirectional=True)
        self.head = nn.Linear(128, 28)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.embed(x), lengths, batch_first=True, enforce_sorted=False)
        states, _ = self.lstm(packed)
        states, _ = pad_packed_sequence(states, batch_first=True, padding_value=-torch.inf)
        return torch.sigmoid(self.head(states.amax(dim=1)))

word_counts = Counter()
for text in train["text"]:
    for word in tokenize(text):
        word_counts[word] += 1
vocab = {"<pad>": 0, "<unk>": 1}
for word, count in word_counts.items():
    if count >= 2:
        vocab[word] = len(vocab)
bilstm = BiLSTM(len(vocab))
bilstm.eval()

# turn each comment into word ids (1 is <unk>), then run batches of 128 like the notebook
times = []
for run in range(3):
    start = time.perf_counter()
    sequences = []
    for text in test["text"]:
        ids = []
        for word in tokenize(text):
            ids.append(vocab.get(word, 1))
        if len(ids) == 0:
            ids = [1]
        sequences.append(torch.tensor(ids))
    with torch.no_grad():
        for batch_start in range(0, len(sequences), 128):
            batch = sequences[batch_start:batch_start + 128]
            lengths = []
            for sequence in batch:
                lengths.append(len(sequence))
            bilstm(pad_sequence(batch, batch_first=True), torch.tensor(lengths))
    times.append(time.perf_counter() - start)
times.sort()
print("BiLSTM:", round(times[1], 2), "seconds")
print("BiLSTM parameters:", count_parameters(bilstm))

# DistilBERT, same tokenizer settings and eval batch size 16 like notebook 03
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
distilbert = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=28, problem_type="multi_label_classification")
distilbert.eval()

times = []
for run in range(3):
    start = time.perf_counter()
    encoded = tokenizer(list(test["text"]), truncation=True, padding=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        for batch_start in range(0, len(test), 16):
            input_ids = encoded["input_ids"][batch_start:batch_start + 16]
            attention_mask = encoded["attention_mask"][batch_start:batch_start + 16]
            distilbert(input_ids=input_ids, attention_mask=attention_mask)
    times.append(time.perf_counter() - start)
times.sort()
print("DistilBERT:", round(times[1], 2), "seconds")
distilbert_parameters = count_parameters(distilbert)
print("DistilBERT parameters:", distilbert_parameters)
print("DistilBERT size as float32:", round(distilbert_parameters * 4 / 1000000, 1), "MB")
