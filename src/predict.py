"""
Genera los CSVs de predicción para Codabench en el formato exacto requerido.

Uso:
    uv run python src/predict.py \
        --test_file data/raw/public_test.csv \
        --output_dir submissions/
"""

import argparse
import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_TASK1 = "models/task1/best"
MODEL_TASK2 = "models/task2/best"
MODEL_TASK3 = "models/task3/best"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_file", default="data/raw/public_test.csv")
    parser.add_argument("--output_dir", default="submissions/")
    parser.add_argument("--model_task1", default=MODEL_TASK1)
    parser.add_argument("--model_task2", default=MODEL_TASK2)
    parser.add_argument("--model_task3", default=MODEL_TASK3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_length", type=int, default=512)
    return parser.parse_args()


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_inference(model, tokenizer, lyrics: list[str], batch_size: int, max_length: int, device):
    model.eval()
    all_logits = []

    for i in range(0, len(lyrics), batch_size):
        batch = lyrics[i : i + batch_size]
        enc = tokenizer(
            batch,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits
        all_logits.append(logits.cpu().float().numpy())

    return np.concatenate(all_logits, axis=0)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = get_device()
    print(f"Dispositivo: {device}")

    df_test = pd.read_csv(args.test_file, dtype=str)
    df_test["lyrics"] = df_test["lyrics"].fillna("").str.strip()
    lyrics = df_test["lyrics"].tolist()
    ids = list(range(len(lyrics)))
    print(f"Test songs: {len(lyrics)}")

    # ── Task 1 ─────────────────────────────────────────────────────────────
    print("\nTask 1 — Misogyny Detection...")
    tokenizer1 = AutoTokenizer.from_pretrained(args.model_task1)
    model1 = AutoModelForSequenceClassification.from_pretrained(args.model_task1).to(device)
    logits1 = run_inference(model1, tokenizer1, lyrics, args.batch_size, args.max_length, device)
    preds1_idx = np.argmax(logits1, axis=-1)
    preds1 = ["M" if p == 1 else "NM" for p in preds1_idx]

    pd.DataFrame({"id": ids, "preds": preds1}).to_csv(
        os.path.join(args.output_dir, "task_1_predictions.csv"), index=False
    )
    print(f"  M: {preds1.count('M')} | NM: {preds1.count('NM')}")

    # ── Task 2 ─────────────────────────────────────────────────────────────
    print("\nTask 2 — Misogyny Type (multi-label)...")
    tokenizer2 = AutoTokenizer.from_pretrained(args.model_task2)
    model2 = AutoModelForSequenceClassification.from_pretrained(args.model_task2).to(device)
    logits2 = run_inference(model2, tokenizer2, lyrics, args.batch_size, args.max_length, device)
    probs2 = 1 / (1 + np.exp(-logits2))
    preds2 = (probs2 >= 0.5).astype(int)

    pd.DataFrame({
        "id": ids,
        "S": preds2[:, 0],
        "V": preds2[:, 1],
        "H": preds2[:, 2],
    }).to_csv(os.path.join(args.output_dir, "task_2_predictions.csv"), index=False)
    print(f"  S pos: {preds2[:,0].sum()} | V pos: {preds2[:,1].sum()} | H pos: {preds2[:,2].sum()}")

    # ── Task 3 ─────────────────────────────────────────────────────────────
    print("\nTask 3 — Stereotype Identification...")
    tokenizer3 = AutoTokenizer.from_pretrained(args.model_task3)
    model3 = AutoModelForSequenceClassification.from_pretrained(args.model_task3).to(device)
    logits3 = run_inference(model3, tokenizer3, lyrics, args.batch_size, args.max_length, device)
    preds3_idx = np.argmax(logits3, axis=-1)
    preds3 = ["Y" if p == 1 else "N" for p in preds3_idx]

    pd.DataFrame({"id": ids, "preds": preds3}).to_csv(
        os.path.join(args.output_dir, "task_3_predictions.csv"), index=False
    )
    print(f"  Y: {preds3.count('Y')} | N: {preds3.count('N')}")

    # ── ZIP ────────────────────────────────────────────────────────────────
    zip_path = os.path.join(args.output_dir, "submission.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ["task_1_predictions.csv", "task_2_predictions.csv", "task_3_predictions.csv"]:
            zf.write(os.path.join(args.output_dir, name), arcname=name)

    print(f"\nSubmission lista: {zip_path}")


if __name__ == "__main__":
    main()
