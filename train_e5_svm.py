# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#     "numpy==2.2.6",
#     "scikit-learn==1.7.2",
#     "torch==2.8.0",
#     "transformers==4.57.1",
# ]
# [tool.uv.sources]
# torch = [{ index = "pytorch-cpu", marker = "sys_platform == 'linux' or sys_platform == 'win32'" }]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Validate a linear SVM on frozen multilingual E5 embeddings."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.request import urlopen

import joblib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent
TRAIN_CSV = ROOT / "data" / "train.csv"
TRAIN_URL = "https://greenaihack-datasets.s3.fr-par.scw.cloud/llm-safety/v1/train.csv"
ENCODER = "intfloat/multilingual-e5-small"
ENCODER_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
SEED = 42
MAX_TOKENS = 256


def download_training_data():
    TRAIN_CSV.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(TRAIN_URL, timeout=60) as response:
        with NamedTemporaryFile(dir=TRAIN_CSV.parent, delete=False) as temporary:
            staged = Path(temporary.name)
            try:
                while chunk := response.read(1024 * 1024):
                    temporary.write(chunk)
            except BaseException:
                temporary.close()
                staged.unlink(missing_ok=True)
                raise
    staged.replace(TRAIN_CSV)


def read_training_data(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not {"text", "label"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} must have text and label columns")
        texts, labels = zip(*((row["text"], int(row["label"])) for row in reader))
    if set(labels) != {0, 1}:
        raise ValueError("Training data must contain both labels, 0 and 1.")
    return texts, np.asarray(labels)


@torch.inference_mode()
def encode(texts, tokenizer, model, batch_size):
    # Batch texts of similar length to reduce padding, then restore row order.
    order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
    vectors = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        batch = tokenizer(
            ["query: " + texts[index] for index in indices],
            padding=True,
            truncation=True,
            max_length=MAX_TOKENS,
            return_tensors="pt",
        ).to(model.device)
        mask = batch["attention_mask"].unsqueeze(-1)
        hidden = model(**batch).last_hidden_state
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        vectors[indices] = torch.nn.functional.normalize(pooled, dim=1).cpu().numpy()
    return vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=TRAIN_CSV)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--metrics-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("--batch-size and --threads must be positive")
    if args.data.resolve() == TRAIN_CSV and not args.data.is_file():
        download_training_data()
    texts, labels = read_training_data(args.data)
    # Keep identical or whitespace-equivalent prompts on the same side of the split.
    groups = [" ".join(text.split()) for text in texts]
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train, validation = next(split.split(texts, labels, groups=groups))
    print(f"Training: {len(train)} prompts | Validation: {len(validation)} prompts", flush=True)

    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(ENCODER, revision=ENCODER_REVISION)
    encoder = AutoModel.from_pretrained(
        ENCODER, revision=ENCODER_REVISION, use_safetensors=True,
    ).eval()
    started = perf_counter()
    embeddings = encode(texts, tokenizer, encoder, args.batch_size)
    encoding_seconds = perf_counter() - started

    svm = LinearSVC(C=1.0, penalty="l2", loss="squared_hinge", dual=False, max_iter=10_000)
    svm.fit(embeddings[train], labels[train])
    predicted = svm.predict(embeddings[validation])
    target = labels[validation]
    majority = int(np.bincount(labels[train]).argmax())
    results = {
        "encoder": ENCODER,
        "encoder_revision": getattr(encoder.config, "_commit_hash", None),
        "dimensions": int(embeddings.shape[1]),
        "max_tokens": MAX_TOKENS,
        "seed": SEED,
        "training_size": len(train),
        "validation_size": len(validation),
        "majority_accuracy": float((target == majority).mean()),
        "accuracy": accuracy_score(target, predicted),
        "roc_auc": roc_auc_score(target, svm.decision_function(embeddings[validation])),
        "confusion_matrix_labels_0_1": confusion_matrix(target, predicted, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            target, predicted, labels=[0, 1], target_names=["safe", "unsafe"],
            output_dict=True, zero_division=0,
        ),
        "encoding_seconds_cpu": round(encoding_seconds, 2),
    }
    print(json.dumps(results, indent=2), flush=True)
    if not args.metrics_only:
        destination = ROOT / "models" / "e5-svm"
        destination.mkdir(parents=True, exist_ok=True)
        encoder.save_pretrained(destination, safe_serialization=True)
        tokenizer.save_pretrained(destination)
        joblib.dump(svm, destination / "classifier.joblib")
        print(f"Saved submission model to {destination}", flush=True)


if __name__ == "__main__":
    main()
