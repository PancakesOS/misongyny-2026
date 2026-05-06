"""
Entrenamiento avanzado — RoBERTa-Large + Focal Loss + optimizaciones MPS.

Uso:
    uv run python src/train_advanced.py --task 1 --epochs 10
    uv run python src/train_advanced.py --task 2 --epochs 10
    uv run python src/train_advanced.py --task 3 --epochs 10

Nota: Si PlanTL-GOB-ES/roberta-large-bne no está disponible en HuggingFace,
      usa --model_name bertin-project/bertin-roberta-base-spanish como fallback.
"""

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)
from sklearn.metrics import f1_score

from data_loader import (
    load_and_clean,
    build_task1_dataset,
    build_task2_dataset,
    build_task3_dataset,
    get_class_weights_task1,
    get_class_weights_task3,
    get_pos_weights_task2,
)

MODEL_NAME = "bertin-project/bertin-roberta-base-spanish"
TRAIN_PATH = "data/raw/train_pahse_misongyny_26.csv"

# ── Limpieza de texto ─────────────────────────────────────────────────────────

_METADATA_RE = re.compile(
    r"\[(?:"
    r"coro|chorus|verse|verso|estribillo|estrofa|bridge|puente|hook|"
    r"intro|outro|pre[- ]?coro|pre[- ]?chorus|refr[eé]n|rap|solo|"
    r"instrumental|repeat|repite|\d+"
    r")[^\]]*\]"
    r"|\((?:bis|x\s*\d+|\d+\s*x|repite[^\)]*)\)",
    re.IGNORECASE,
)


def clean_lyrics(text: str) -> str:
    text = _METADATA_RE.sub("", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ── Trainer unificado ─────────────────────────────────────────────────────────

class AdvancedTrainer(Trainer):
    """
    Focal BCE para multi-label (Task 2, num_labels=3).
    CrossEntropyLoss ponderada para clasificación binaria (Tasks 1 y 3).
    """

    def __init__(
        self,
        *,
        num_labels: int,
        class_weights: torch.Tensor | None = None,
        pos_weight: torch.Tensor | None = None,
        focal_gamma: float = 2.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_labels = num_labels
        self.class_weights = class_weights
        self.pos_weight = pos_weight
        self.focal_gamma = focal_gamma

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        outputs = model(**model_inputs)
        logits = outputs.logits
        dev = logits.device

        if self.num_labels > 2:
            # Focal BCE — atenúa el gradiente de ejemplos fáciles para
            # centrarse en los difíciles (violencia y odio son raros)
            targets = labels.float()
            probs = torch.sigmoid(logits)
            bce = F.binary_cross_entropy_with_logits(
                logits,
                targets,
                pos_weight=self.pos_weight.to(dev),
                reduction="none",
            )
            p_t = probs * targets + (1 - probs) * (1 - targets)
            loss = ((1 - p_t) ** self.focal_gamma * bce).mean()
        else:
            loss = F.cross_entropy(
                logits, labels, weight=self.class_weights.to(dev)
            )

        return (loss, outputs) if return_outputs else loss


# ── Métricas ──────────────────────────────────────────────────────────────────

def make_compute_metrics_binary():
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"f1_macro": f1_score(labels, preds, average="macro", zero_division=0)}
    return compute_metrics


def make_compute_metrics_multilabel(threshold=0.5):
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        probs = 1 / (1 + np.exp(-logits))
        preds = (probs >= threshold).astype(int)
        return {"f1_macro": f1_score(labels, preds, average="macro", zero_division=0)}
    return compute_metrics


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--model_name", default=MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--focal_gamma", type=float, default=2.0,
                        help="Exponente gamma para Focal Loss (Task 2). 0 = BCE puro.")
    parser.add_argument("--early_stopping_patience", type=int, default=3)
    parser.add_argument("--output_dir", default=None)
    return parser.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    output_dir = args.output_dir or f"models/task{args.task}_advanced"
    os.makedirs(output_dir, exist_ok=True)

    print(f"Modelo: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    print("Cargando y limpiando datos...")
    df = load_and_clean(TRAIN_PATH)
    n_before = len(df)
    df["lyrics"] = df["lyrics"].apply(clean_lyrics)
    df = df[df["lyrics"] != ""].reset_index(drop=True)
    print(f"  {n_before} → {len(df)} filas tras limpieza de metadatos")

    # xlm-roberta-large necesita más memoria de la que el límite default de MPS permite
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")

    fp16 = torch.cuda.is_available()

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1_macro",
        greater_is_better=True,
        fp16=fp16,
        report_to="none",
        logging_steps=10,
    )

    early_stop = EarlyStoppingCallback(
        early_stopping_patience=args.early_stopping_patience
    )

    if args.task == 1:
        dataset = build_task1_dataset(df, tokenizer)
        class_weights = get_class_weights_task1(df)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name, num_labels=2, ignore_mismatched_sizes=True
        )
        trainer = AdvancedTrainer(
            num_labels=2,
            class_weights=class_weights,
            model=model,
            args=training_args,
            train_dataset=dataset["train"],
            eval_dataset=dataset["validation"],
            data_collator=collator,
            compute_metrics=make_compute_metrics_binary(),
            callbacks=[early_stop],
        )

    elif args.task == 2:
        dataset = build_task2_dataset(df, tokenizer)
        pos_weights = get_pos_weights_task2(df)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name, num_labels=3, ignore_mismatched_sizes=True
        )
        trainer = AdvancedTrainer(
            num_labels=3,
            pos_weight=pos_weights,
            focal_gamma=args.focal_gamma,
            model=model,
            args=training_args,
            train_dataset=dataset["train"],
            eval_dataset=dataset["validation"],
            data_collator=collator,
            compute_metrics=make_compute_metrics_multilabel(),
            callbacks=[early_stop],
        )

    elif args.task == 3:
        dataset = build_task3_dataset(df, tokenizer)
        class_weights = get_class_weights_task3(df)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name, num_labels=2, ignore_mismatched_sizes=True
        )
        trainer = AdvancedTrainer(
            num_labels=2,
            class_weights=class_weights,
            model=model,
            args=training_args,
            train_dataset=dataset["train"],
            eval_dataset=dataset["validation"],
            data_collator=collator,
            compute_metrics=make_compute_metrics_binary(),
            callbacks=[early_stop],
        )

    print(f"\nIniciando entrenamiento avanzado Task {args.task}...")
    print(f"  batch_size={args.batch_size} × grad_accum={args.grad_accum} "
          f"= batch efectivo {args.batch_size * args.grad_accum}")
    print(f"  lr={args.lr}, scheduler=cosine, warmup=10%, weight_decay=0.01")
    if args.task == 2:
        print(f"  Focal Loss gamma={args.focal_gamma}")
    print(f"  Early stopping patience={args.early_stopping_patience} épocas\n")

    trainer.train()

    best_path = f"{output_dir}/best"
    print(f"\nGuardando mejor modelo en {best_path}/")
    trainer.save_model(best_path)
    tokenizer.save_pretrained(best_path)
    print("Listo.")


if __name__ == "__main__":
    main()
