# Classifying Emotions in Reddit Comments

CS4120 final project by Ahaan Kallat, Rusheel Sharma, Daniel Rachev and Nicholas Pfeiffer.

We compare TF-IDF with logistic regression, a BiLSTM and DistilBERT on multi-label emotion
classification using the GoEmotions dataset (27 emotions plus neutral, and a comment can have more
than one).

## Results

| Model | Dev macro-F1 | Test macro-F1 | Test micro-F1 | Train time | Predict time (same laptop CPU) | Params |
|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.465 | 0.454 | 0.519 | 16 s (CPU) | 0.04 s | 1.63M |
| BiLSTM | 0.439 | 0.438 | 0.539 | 41 s (CPU) | 0.22 s | 1.39M |
| DistilBERT | 0.501 | 0.482 | 0.586 | 56 min (GPU) | 28 s | 67.0M |

## Colab notebooks

We originally wrote and ran each model in a shared Google Colab notebook. The notebooks in
`notebooks/` are copies of those with the outputs from our runs, so the numbers in the report can be
checked against them. We only added short comments.

- `01_data_exploration_and_tfidf.ipynb`: data checks, label stats and the TF-IDF baseline
  ([Colab](https://colab.research.google.com/drive/1O215a4H-RcWCzFyckex6w4jmH1fiU5Os))
- `02_bilstm.ipynb`: the BiLSTM and its learning curve
  ([Colab](https://colab.research.google.com/drive/1u_IHAT_U2nmdl4Spd1Rd_LfENf4Hygti))
- `03_distilbert.ipynb`: fine-tuning DistilBERT
  ([Colab](https://colab.research.google.com/drive/177sNgt_1C6vu0H9IB8eXs_XI59cjsV4i))

The scripts in `scripts/` were added later for the extra results in the report (the TF-IDF learning
curve, timing all three models on the same computer, and the error analysis).

## Setup

```bash
pip install -r requirements.txt
python scripts/download_data.py
```

The dataset isn't stored in the repo. The download script gets it from the
[GoEmotions repo](https://github.com/google-research/google-research/tree/master/goemotions) and puts
it in `data/`. The notebooks download it on their own.

## Running the code

Notebooks: open them in Colab or Jupyter and run all cells. Notebooks 01 and 02 run fine on a CPU.
Notebook 03 needs a GPU (it took about 56 minutes on a Colab GPU).

Scripts (run from the repo root):

```bash
python scripts/tfidf_learning_curve.py   # TF-IDF results and learning curve
python scripts/bilstm_rerun.py           # BiLSTM test predictions for the error analysis
python scripts/error_analysis.py         # comments both models get wrong
python scripts/time_predictions.py       # prediction times and parameter counts (takes a few minutes)
python scripts/make_figures.py           # the two figures from the report (saved to results/figures/)
```

## Notes

- All settings and thresholds were picked on the dev split, and the test split was only used once
  for each final model.
- The BiLSTM and DistilBERT results can change a bit between machines even with a fixed seed. Our
  rerun of the BiLSTM got 0.426 test macro-F1 instead of 0.438, so the report uses the notebook numbers.

## Project AI Disclosure

- We used AI assistance for documentation and formatting. We also sometimes saw Google's AI Overviews when searching for documentation, since they show up automatically in search results.
