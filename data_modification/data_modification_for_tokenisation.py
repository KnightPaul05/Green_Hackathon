from pathlib import Path

import pandas as pd
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

project_dir = Path(__file__).resolve().parent.parent
csv_path = project_dir / "data" / "train_pur.csv"

df = pd.read_csv(csv_path)
train_texts = df["text"].dropna().astype(str).tolist()

tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

trainer = trainers.BpeTrainer(
    vocab_size=4000,
    min_frequency=2,
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    special_tokens=["[PAD]"],
)

tokenizer.train_from_iterator(train_texts, trainer=trainer)

import json

# On conserve les labels de chaque phrase.
result = df.loc[
    df["text"].notna(), ["id", "text", "label", "label_str"]
].copy()

# Le tokenizer renvoie les tokens et leurs IDs dans le même ordre que les phrases.
encodings = tokenizer.encode_batch(result["text"].astype(str).tolist())

# Dans le CSV, chaque liste est stockée sous forme de JSON.
result["tokens"] = [
    json.dumps(encoding.tokens, ensure_ascii=False) for encoding in encodings
]
result["token_ids"] = [
    json.dumps(encoding.ids) for encoding in encodings
]

output_path = project_dir / "data" / "train_tokenized.csv"
result.to_csv(output_path, index=False, encoding="utf-8")
tokenizer.save(str(project_dir / "data" / "tokenizer.json"))

print(f"{len(result)} lignes enregistrées dans {output_path}")
print(result[["token_ids", "label", "label_str"]].head(3).to_string(index=False))