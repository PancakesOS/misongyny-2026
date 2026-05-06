"""
Carga, limpia y tokeniza los datos para las 3 subtareas de MiSonGyny 2026.

Uso standalone (verificación):
    uv run python src/data_loader.py
"""

import pandas as pd
import torch
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

MODEL_NAME = "bertin-project/bertin-roberta-base-spanish"
TRAIN_PATH = "data/raw/train_pahse_misongyny_26.csv"
TEST_PATH = "data/raw/public_test.csv"


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    df["lyrics"] = df["lyrics"].fillna("").str.strip()
    df = df[df["lyrics"] != ""].reset_index(drop=True)
    return df


def _tokenize(examples, tokenizer, max_length=512):
    return tokenizer(
        examples["lyrics"],
        truncation=True,
        max_length=max_length,
        padding=False,
    )


def build_task1_dataset(df: pd.DataFrame, tokenizer, test_size=0.1) -> DatasetDict:
    d = df[["lyrics", "is_misogynistic"]].copy()
    d["label"] = (d["is_misogynistic"] == "M").astype(int)

    train_df, val_df = train_test_split(
        d, test_size=test_size, stratify=d["label"], random_state=42
    )

    def make_ds(frame):
        ds = Dataset.from_dict({"lyrics": frame["lyrics"].tolist(), "label": frame["label"].tolist()})
        return ds.map(lambda ex: _tokenize(ex, tokenizer), batched=True, remove_columns=["lyrics"])

    return DatasetDict({"train": make_ds(train_df), "validation": make_ds(val_df)})


def build_task2_dataset(df: pd.DataFrame, tokenizer, test_size=0.1) -> DatasetDict:
    d = df[df["is_misogynistic"] == "M"].copy()
    d = d[["lyrics", "type_sexualization", "type_violence", "type_hate"]].copy()

    def to_float(col):
        return pd.to_numeric(col, errors="coerce").fillna(0.0).astype(float)

    d["S"] = to_float(d["type_sexualization"])
    d["V"] = to_float(d["type_violence"])
    d["H"] = to_float(d["type_hate"])

    labels = d[["S", "V", "H"]].values.tolist()
    lyrics = d["lyrics"].tolist()

    idx = list(range(len(lyrics)))
    train_idx, val_idx = train_test_split(idx, test_size=test_size, random_state=42)

    def make_ds(indices):
        ds = Dataset.from_dict({
            "lyrics": [lyrics[i] for i in indices],
            "labels": [labels[i] for i in indices],
        })
        return ds.map(lambda ex: _tokenize(ex, tokenizer), batched=True, remove_columns=["lyrics"])

    return DatasetDict({"train": make_ds(train_idx), "validation": make_ds(val_idx)})


def build_task3_dataset(df: pd.DataFrame, tokenizer, test_size=0.1) -> DatasetDict:
    d = df[df["is_misogynistic"] == "M"].copy()
    d = d[d["has_gender_stereotype"].isin(["Y", "N"])].copy()
    d["label"] = (d["has_gender_stereotype"] == "Y").astype(int)

    train_df, val_df = train_test_split(
        d[["lyrics", "label"]], test_size=test_size, stratify=d["label"], random_state=42
    )

    def make_ds(frame):
        ds = Dataset.from_dict({"lyrics": frame["lyrics"].tolist(), "label": frame["label"].tolist()})
        return ds.map(lambda ex: _tokenize(ex, tokenizer), batched=True, remove_columns=["lyrics"])

    return DatasetDict({"train": make_ds(train_df), "validation": make_ds(val_df)})


def get_class_weights_task1(df: pd.DataFrame) -> torch.Tensor:
    labels = (df["is_misogynistic"] == "M").astype(int).values
    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=labels)
    return torch.tensor(weights, dtype=torch.float)


def get_class_weights_task3(df: pd.DataFrame) -> torch.Tensor:
    d = df[df["is_misogynistic"] == "M"]
    d = d[d["has_gender_stereotype"].isin(["Y", "N"])]
    labels = (d["has_gender_stereotype"] == "Y").astype(int).values
    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=labels)
    return torch.tensor(weights, dtype=torch.float)


def get_pos_weights_task2(df: pd.DataFrame) -> torch.Tensor:
    d = df[df["is_misogynistic"] == "M"].copy()

    def to_float(col):
        return pd.to_numeric(d[col], errors="coerce").fillna(0.0)

    results = []
    for col in ["type_sexualization", "type_violence", "type_hate"]:
        vals = to_float(col)
        pos = vals.sum()
        neg = len(vals) - pos
        results.append(neg / pos if pos > 0 else 1.0)

    return torch.tensor(results, dtype=torch.float)


if __name__ == "__main__":
    from transformers import AutoTokenizer

    print("Cargando tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Cargando datos...")
    df = load_and_clean(TRAIN_PATH)
    print(f"  Train limpio: {len(df)} filas")

    print("\n--- Task 1 ---")
    ds1 = build_task1_dataset(df, tokenizer)
    print(f"  train: {len(ds1['train'])} | val: {len(ds1['validation'])}")
    print(f"  Ejemplo: {ds1['train'][0]}")
    w1 = get_class_weights_task1(df)
    print(f"  class_weights: {w1}")

    print("\n--- Task 2 ---")
    ds2 = build_task2_dataset(df, tokenizer)
    print(f"  train: {len(ds2['train'])} | val: {len(ds2['validation'])}")
    print(f"  Ejemplo labels: {ds2['train'][0]['labels']}")
    pw2 = get_pos_weights_task2(df)
    print(f"  pos_weights [S,V,H]: {pw2}")

    print("\n--- Task 3 ---")
    ds3 = build_task3_dataset(df, tokenizer)
    print(f"  train: {len(ds3['train'])} | val: {len(ds3['validation'])}")
    print(f"  Ejemplo: {ds3['train'][0]}")
    w3 = get_class_weights_task3(df)
    print(f"  class_weights: {w3}")

    print("\nOK — data_loader listo.")
