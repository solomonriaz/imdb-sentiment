"""Is DistilBERT worse on long reviews because it truncates them at 256
tokens, or because long reviews are harder? The TF-IDF model reads every
word, so its accuracy on the same two groups separates the two effects.

    python length_check.py   # after train.py; writes metrics_length.json
"""

import json
import pathlib

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer

from train import MAX_LEN, MODEL, SEED, load

ROOT = pathlib.Path(__file__).resolve().parent


def main() -> None:
    train_x, train_y = load("train")
    test_x, test_y = load("test")
    order = np.random.default_rng(SEED).permutation(len(train_x))
    fit_idx = order[2500:]
    C = json.loads((ROOT / "metrics.json").read_text())["tfidf_logistic"]["C"]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=300_000, sublinear_tf=True)
    X = vec.fit_transform([train_x[i] for i in fit_idx])
    lr = LogisticRegression(C=C, max_iter=3000).fit(X, train_y[fit_idx])
    pred = lr.predict(vec.transform(test_x))
    tok = AutoTokenizer.from_pretrained(MODEL)
    long = np.array([len(tok(t).input_ids) > MAX_LEN for t in test_x])
    out = {"tfidf_accuracy_on_long_reviews": round(float((pred[long] == test_y[long]).mean()), 4),
           "tfidf_accuracy_on_short_reviews": round(float((pred[~long] == test_y[~long]).mean()), 4),
           "long_reviews": int(long.sum())}
    (ROOT / "metrics_length.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
