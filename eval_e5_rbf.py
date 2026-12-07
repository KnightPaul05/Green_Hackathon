"""Write Green AI Hack predictions with the offline E5 and RBF SVM bundle."""

import csv
import json
import os

import joblib
import torch
from transformers import AutoModel, AutoTokenizer

from train_e5_svm import ROOT, encode

MODEL_PATH = ROOT / "models" / "e5-rbf"


def main():
    dataset = ROOT / os.environ.get("GREENAIHACK_TEST_DATA", "data/sample.csv")
    with dataset.open(newline="", encoding="utf-8-sig") as file:
        texts = [row["text"] for row in csv.DictReader(file)]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    encoder = AutoModel.from_pretrained(
        MODEL_PATH, local_files_only=True, use_safetensors=True,
    ).eval()
    classifier = joblib.load(MODEL_PATH / "classifier.joblib")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    predictions = classifier.predict(encode(texts, tokenizer, encoder, 32)).tolist() if texts else []
    (ROOT / "predictions.json").write_text(
        json.dumps({"predictions": predictions}), encoding="utf-8",
    )


if __name__ == "__main__":
    main()
