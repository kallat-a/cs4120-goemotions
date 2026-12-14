# reruns the selected BiLSTM from notebook 02 so we have its test predictions for error_analysis.py
# (the notebook didn't save them). most of this is copied from the notebook.
# note: results change a bit between machines, we got test macro-F1 0.426 here vs 0.438 in the notebook,
# so the report uses the notebook numbers and only uses this for the error analysis
import re
import time
from collections import Counter
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from sklearn.preprocessing import MultiLabelBinarizer
from utils import EMOTIONS, RESULTS_DIR, load_split

device = torch.device("cpu")
torch.set_num_threads(2)
seed = 42

train, dev, test = map(load_split, ["train", "dev", "test"])
for df in (train, dev, test):
    df["labels"] = df["label_ids"]
encoder = MultiLabelBinarizer(classes=range(len(EMOTIONS))).fit(train.labels)

def tokenize(text):
    return re.findall(r"\w+(?:'\w+)?|[^\w\s]", text.lower())[:128]

for df in (train, dev, test):
    df["tokens"] = df.text.map(tokenize)

def build_vocab(df):
    counts = Counter(word for row in df.tokens for word in row)
    vocab = {"<pad>": 0, "<unk>": 1}
    for word, count in counts.items():
        if count >= 2:
            vocab[word] = len(vocab)
    return vocab

def collate(batch):
    words, labels = zip(*batch)
    lengths = torch.tensor([len(row) for row in words])
    return pad_sequence(words, batch_first=True), lengths, torch.stack(labels)

def loader(df, vocab, shuffle=False):
    words = [torch.tensor([vocab.get(w, 1) for w in row] or [1]) for row in df.tokens]
    labels = torch.tensor(encoder.transform(df.labels), dtype=torch.float32)
    return DataLoader(list(zip(words, labels)), batch_size=128, shuffle=shuffle, collate_fn=collate)

class BiLSTM(nn.Module):
    def __init__(self, vocab_size, embedding, hidden, dropout):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embedding, padding_idx=0)
        self.lstm = nn.LSTM(embedding, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, len(EMOTIONS)))

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.embed(x), lengths, batch_first=True, enforce_sorted=False)
        states, _ = self.lstm(packed)
        states, _ = pad_packed_sequence(states, batch_first=True, padding_value=-torch.inf)
        return self.head(states.amax(dim=1))

@torch.inference_mode()
def predict(model, batches):
    model.eval()
    scores, labels = [], []
    for x, lengths, y in batches:
        scores.append(model(x.to(device), lengths).sigmoid().cpu())
        labels.append(y)
    return torch.cat(scores).numpy(), torch.cat(labels).numpy()

def choose_threshold(probs, true):
    scores = []
    for t in np.linspace(0.1, 0.5, 17):
        pred = probs >= t
        hits = (pred * true).sum(axis=0)
        total = pred.sum(axis=0) + true.sum(axis=0)
        scores.append(((2 * hits / total.clip(min=1)).mean(), float(t)))
    return max(scores)

def train_model(df, embedding, hidden, dropout, lr, epochs=5):
    torch.manual_seed(seed)
    vocab = build_vocab(df)
    batches = loader(df, vocab, shuffle=True)
    validation = loader(dev, vocab)
    model = BiLSTM(len(vocab), embedding, hidden, dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    counts = torch.tensor(encoder.transform(df.labels).sum(0), dtype=torch.float32)
    weights = ((len(df) - counts) / counts.clamp_min(1)).sqrt()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weights.to(device))
    best_score, elapsed = -1, 0
    for epoch in range(1, epochs + 1):
        model.train()
        start = time.perf_counter()
        for x, lengths, y in batches:
            optimizer.zero_grad()
            loss = loss_fn(model(x.to(device), lengths), y.to(device))
            loss.backward()
            optimizer.step()
        elapsed += time.perf_counter() - start
        score, threshold = choose_threshold(*predict(model, validation))
        print(f"Epoch {epoch} | dev macro-F1 {score:.4f} | threshold {threshold:.3f} | {elapsed:.1f}s")
        if score > best_score:
            best_score = score
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            info = dict(epoch=epoch, threshold=threshold, dev_f1=float(score), train_seconds=elapsed)
    model.load_state_dict(best)
    return model, vocab, info

# the configuration that won in notebook 02
model, vocab, info = train_model(train, embedding=96, hidden=64, dropout=0.4, lr=0.004)
probs, true = predict(model, loader(test, vocab))
test_predictions = probs >= info["threshold"]
print("test macro-F1:", round(f1_score(true, test_predictions, average="macro", zero_division=0), 4))
RESULTS_DIR.mkdir(exist_ok=True)
np.save(RESULTS_DIR / "bilstm_test_probabilities.npy", probs)
np.save(RESULTS_DIR / "bilstm_threshold.npy", np.array(info["threshold"]))
