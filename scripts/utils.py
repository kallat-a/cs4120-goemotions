# helper functions shared by the scripts
from pathlib import Path
import numpy as np
import pandas as pd

# paths are relative to the repo root, so run the scripts from there
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

# label names in the same order as the label ids in the dataset
EMOTIONS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion",
    "curiosity", "desire", "disappointment", "disapproval", "disgust", "embarrassment",
    "excitement", "fear", "gratitude", "grief", "joy", "love", "nervousness", "optimism",
    "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral"
]

def load_split(name):
    df = pd.read_csv(DATA_DIR / f"{name}.tsv", sep="\t", header=None, names=["text", "labels", "id"], keep_default_na=False)
    # the labels column is a string like "3,15" so turn it into a list of ints
    label_ids = []
    for labels in df["labels"]:
        ids = []
        for label in labels.split(","):
            ids.append(int(label))
        label_ids.append(ids)
    df["label_ids"] = label_ids
    return df

def multi_hot(df):
    # one row per comment and one column per emotion, 1 if the comment has that emotion
    labels = np.zeros((len(df), len(EMOTIONS)), dtype=int)
    row = 0
    for ids in df["label_ids"]:
        for label_id in ids:
            labels[row][label_id] = 1
        row += 1
    return labels
