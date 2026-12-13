"""Score your own text with the fine-tuned model saved by train.py.

    python predict.py "A slow start, but the last hour is wonderful."
"""

import pathlib
import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = pathlib.Path(__file__).resolve().parent / "model"


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
    for text in sys.argv[1:]:
        with torch.no_grad():
            p = torch.softmax(model(**tok(text, return_tensors="pt", truncation=True,
                                          max_length=256)).logits, -1)[0, 1].item()
        print(f"{p:.3f} positive  {text}")


if __name__ == "__main__":
    main()
