"""Compare a linear SVM and a tuned RBF SVM on frozen E5 embeddings."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import joblib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold
from sklearn.svm import LinearSVC, SVC
from transformers import AutoModel, AutoTokenizer

from train_e5_svm import (
    ENCODER,
    ENCODER_REVISION,
    ROOT,
    SEED,
    TRAIN_CSV,
    download_training_data,
    encode,
    read_training_data,
)

RBF_GRID = {"C": [0.1, 1.0, 10.0], "gamma": [0.125, 0.5, 2.0]}


def fit_and_score(classifier, train_vectors, train_labels, vectors, labels):
    start = perf_counter()
    classifier.fit(train_vectors, train_labels)
    fit_seconds = perf_counter() - start

    classifier.predict(vectors[:1])
    durations = []
    for _ in range(3):
        start = perf_counter()
        predictions = classifier.predict(vectors)
        durations.append(perf_counter() - start)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "unsafe_recall": recall_score(labels, predictions, pos_label=1, zero_division=0),
        "confusion_matrix_labels_0_1": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        "fit_seconds": fit_seconds,
        "classifier_seconds_per_1000_prompts": 1000 * median(durations) / len(vectors),
    }


def compare_classifiers(embeddings, labels, groups):
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train, validation = next(outer.split(embeddings, labels, groups=groups))
    train_vectors = embeddings[train]
    train_labels = labels[train]
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED + 1)
    fit, tune = next(inner.split(train_vectors, train_labels, groups=groups[train]))
    fit_vectors, tune_vectors = train_vectors[fit], train_vectors[tune]
    fit_labels, tune_labels = train_labels[fit], train_labels[tune]

    candidates = []
    for parameters in ParameterGrid(RBF_GRID):
        classifier = SVC(kernel="rbf", cache_size=512, **parameters)
        start = perf_counter()
        classifier.fit(fit_vectors, fit_labels)
        score = accuracy_score(tune_labels, classifier.predict(tune_vectors))
        trial = {
            "parameters": parameters,
            "tuning_accuracy": score,
            "support_vectors": int(classifier.n_support_.sum()),
            "fit_and_score_seconds": perf_counter() - start,
        }
        candidates.append(trial)
        print(json.dumps({"trial": trial}), flush=True)

    # Prefer fewer support vectors at equal tuning accuracy to reduce inference work.
    best = max(candidates, key=lambda row: (row["tuning_accuracy"], -row["support_vectors"]))
    linear = LinearSVC(C=1.0, penalty="l2", loss="squared_hinge", dual=False, max_iter=10_000)
    rbf = SVC(kernel="rbf", cache_size=512, **best["parameters"])
    validation_vectors, validation_labels = embeddings[validation], labels[validation]
    linear_results = fit_and_score(linear, train_vectors, train_labels, validation_vectors, validation_labels)
    rbf_results = fit_and_score(rbf, train_vectors, train_labels, validation_vectors, validation_labels)
    rbf_results["support_vectors"] = int(rbf.n_support_.sum())
    return {
        "training_size": len(train),
        "tuning_size": len(tune),
        "validation_size": len(validation),
        "selected_rbf": best,
        "linear_validation": linear_results,
        "rbf_validation": rbf_results,
        "rbf_accuracy_gain_points": 100 * (rbf_results["accuracy"] - linear_results["accuracy"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=TRAIN_CSV)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--export", action="store_true", help="Refit on all training data and save to models/e5-rbf.")
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("--batch-size and --threads must be positive")
    if args.data.resolve() == TRAIN_CSV and not args.data.is_file():
        download_training_data()
    texts, labels = read_training_data(args.data)
    groups = np.asarray([" ".join(text.split()) for text in texts], dtype=object)

    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(ENCODER, revision=ENCODER_REVISION)
    encoder = AutoModel.from_pretrained(ENCODER, revision=ENCODER_REVISION, use_safetensors=True).eval()
    print(f"Encoding {len(texts)} prompts with {ENCODER}", flush=True)
    start = perf_counter()
    embeddings = encode(texts, tokenizer, encoder, args.batch_size)
    encoding_seconds = perf_counter() - start

    results = compare_classifiers(embeddings, labels, groups)
    results["encoding_seconds_cpu"] = encoding_seconds
    print(json.dumps(results, indent=2), flush=True)

    if args.export:
        classifier = SVC(kernel="rbf", cache_size=512, **results["selected_rbf"]["parameters"])
        classifier.fit(embeddings, labels)
        destination = ROOT / "models" / "e5-rbf"
        destination.mkdir(parents=True, exist_ok=True)
        encoder.save_pretrained(destination, safe_serialization=True)
        tokenizer.save_pretrained(destination)
        joblib.dump(classifier, destination / "classifier.joblib")
        print(f"Saved RBF bundle to {destination}", flush=True)


if __name__ == "__main__":
    main()
