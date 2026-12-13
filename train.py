"""IMDB sentiment: a strong linear baseline against a fine-tuned DistilBERT.

    python scripts/download.py && python train.py

Official split: 25,000 training and 25,000 test reviews, half positive.
2,500 training reviews are held out for choosing the baseline's settings
and DistilBERT's best epoch; the test set is touched once per model.
Writes metrics.json; every number in the README comes from it.
"""

import json
import pathlib
import random
import time

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parent
SEED = 0
MODEL = "distilbert-base-uncased"
MAX_LEN = 256


def load(split: str) -> tuple[list[str], np.ndarray]:
    texts, labels = [], []
    for label, folder in [(0, "neg"), (1, "pos")]:
        for f in sorted((ROOT / "data" / "aclImdb" / split / folder).glob("*.txt")):
            texts.append(f.read_text(encoding="utf-8").replace("<br />", " "))
            labels.append(label)
    return texts, np.array(labels)


def device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def predict(model, tok, texts, dev, batch=64) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], truncation=True, max_length=MAX_LEN, padding=True,
                  return_tensors="pt").to(dev)
        out.append(torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    train_x, train_y = load("train")
    test_x, test_y = load("test")
    order = np.random.default_rng(SEED).permutation(len(train_x))
    val_idx, fit_idx = order[:2500], order[2500:]
    fx, fy = [train_x[i] for i in fit_idx], train_y[fit_idx]
    vx, vy = [train_x[i] for i in val_idx], train_y[val_idx]

    results = {"setup": {"train": len(fx), "validation": len(vx), "test": len(test_x),
                         "model": MODEL, "max_tokens": MAX_LEN, "seed": SEED}}

    # 1. TF-IDF word and bigram features into logistic regression.
    best = None
    for c in [0.5, 1, 2, 4, 8]:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=300_000,
                              sublinear_tf=True)
        Xf = vec.fit_transform(fx)
        lr = LogisticRegression(C=c, max_iter=3000).fit(Xf, fy)
        acc = accuracy_score(vy, lr.predict(vec.transform(vx)))
        if best is None or acc > best[0]:
            best = (acc, c, vec, lr)
    _, c, vec, lr = best
    pred = lr.predict(vec.transform(test_x))
    results["tfidf_logistic"] = {"test_accuracy": round(accuracy_score(test_y, pred), 4),
                                 "test_f1": round(f1_score(test_y, pred), 4), "C": c}
    print(results["tfidf_logistic"], flush=True)

    # 2. DistilBERT fine-tuned for 2 epochs; keep the epoch best on validation.
    dev = device()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    epochs, batch = 2, 16
    steps = epochs * (len(fx) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-5, total_steps=steps, pct_start=0.06,
                                                anneal_strategy="linear")
    start = time.perf_counter()
    best_state, best_acc, history = None, -1.0, []
    rng = np.random.default_rng(SEED)
    for epoch in range(epochs):
        model.train()
        idx = rng.permutation(len(fx))
        for b in range(len(fx) // batch):
            rows = idx[b * batch:(b + 1) * batch]
            enc = tok([fx[i] for i in rows], truncation=True, max_length=MAX_LEN,
                      padding=True, return_tensors="pt").to(dev)
            loss = model(**enc, labels=torch.tensor(fy[rows], device=dev)).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        acc = accuracy_score(vy, predict(model, tok, vx, dev) > 0.5)
        history.append(round(acc, 4))
        print(f"epoch {epoch + 1}: validation accuracy {acc:.4f}", flush=True)
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    took = time.perf_counter() - start
    model.load_state_dict(best_state)
    probs = predict(model, tok, test_x, dev)
    pred = (probs > 0.5).astype(int)
    lengths = np.array([len(tok(t).input_ids) for t in test_x])
    long = lengths > MAX_LEN
    results["distilbert_fine_tuned"] = {
        "test_accuracy": round(accuracy_score(test_y, pred), 4),
        "test_f1": round(f1_score(test_y, pred), 4),
        "validation_accuracy_by_epoch": history,
        "train_minutes": round(took / 60, 1),
        "test_reviews_truncated": int(long.sum()),
        "accuracy_on_truncated_reviews": round(accuracy_score(test_y[long], pred[long]), 4),
        "accuracy_on_untruncated_reviews": round(accuracy_score(test_y[~long], pred[~long]), 4),
    }
    print(results["distilbert_fine_tuned"], flush=True)
    model.save_pretrained(ROOT / "model")
    tok.save_pretrained(ROOT / "model")
    (ROOT / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
