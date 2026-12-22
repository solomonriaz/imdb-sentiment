# imdb-sentiment

Movie-review sentiment on IMDB: a strong TF-IDF baseline against a
fine-tuned DistilBERT. The transformer wins overall, loses on long
reviews, and the cause turns out to be truncation.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img src="assets/results-light.svg" alt="DistilBERT loses accuracy on long reviews because it only reads the start. TF-IDF, reads everything 0.8; DistilBERT, first 256 tokens 5.2">
</picture>

## Setup

- **Data:** Large Movie Review Dataset (Maas et al., 2011). Official
  split: 25,000 reviews for training and 25,000 for testing, half
  positive. 2,500 training reviews are held out to choose the baseline's
  regularisation and DistilBERT's best epoch; each model is scored on the
  test set once.
- **Baseline:** TF-IDF on words and bigrams (300K features) into logistic
  regression.
- **Transformer:** `distilbert-base-uncased` fine-tuned for 2 epochs
  (AdamW, learning rate 3e-5, batch 16), with reviews cut to the first
  **256 tokens**. Trained on an Apple M4 (MPS) in 68 minutes.

## Results

From `metrics.json` (written by `train.py`) and `metrics_length.json`
(written by `length_check.py`).

| Model | Test accuracy | F1 |
|---|---:|---:|
| TF-IDF + logistic regression | 90.32% | 0.904 |
| **DistilBERT, fine-tuned** | **91.52%** | **0.917** |

**On long reviews the transformer loses.** 10,027 test reviews (40%)
are longer than 256 tokens, so DistilBERT sees only their beginning:

| Reviews | TF-IDF (reads everything) | DistilBERT (first 256 tokens) |
|---|---:|---:|
| ≤ 256 tokens (14,973) | 90.63% | **93.58%** |
| > 256 tokens (10,027) | **89.85%** | 88.43% |

Long reviews are barely harder for the model that reads every word
(−0.8 points), but DistilBERT drops 5.2 points on them. So the loss comes
from truncation, not from long reviews being difficult: the verdict is
often in the last paragraph. Reading the head and tail of a review, or
scoring chunks and averaging, would be the next thing to try.

## Try it

```bash
python predict.py "A slow start, but the last hour is wonderful."
```

The model is not perfect at negation. "I wanted to love it. I did not."
scored 0.599 positive when this was written.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download.py   # ~84 MB into data/
python train.py              # ~75 min on an M4; saves model/ and metrics.json
python length_check.py       # writes metrics_length.json
```

## Limitations

- **One run, one seed.** GPU training on MPS is not bit-for-bit
  repeatable, so a rerun may differ by a few tenths of a point.
- **Short training.** Two epochs, no learning-rate search. Published
  DistilBERT results on IMDB reach about 92–93% with full-length inputs
  and longer training.
- **Movie reviews only.** Sarcasm, domain words ("unputdownable") and
  other review sites will behave differently.

## Data

Large Movie Review Dataset v1.0, Andrew Maas et al., Stanford,
downloaded by the script and not included here. DistilBERT weights
(Apache 2.0) from the Hugging Face Hub.

## License

MIT, for the code in this repository.
