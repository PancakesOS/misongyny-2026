"""
Fine-tuning de roberta-base-bne para las 3 subtareas de MiSonGyny 2026.

Uso:
    uv run python src/train.py --task 1 --epochs 5 --batch_size 16
    uv run python src/train.py --task 2 --epochs 5 --batch_size 16
    uv run python src/train.py --task 3 --epochs 5 --batch_size 16
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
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


# ── Métricas ──────────────────────────────────────────────────────────────────

def make_compute_metrics_binary():
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        f1 = f1_score(labels, preds, average="macro", zero_division=0)
        return {"f1_macro": f1}
    return compute_metrics


def make_compute_metrics_multilabel(threshold=0.5):
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        probs = 1 / (1 + np.exp(-logits))  # sigmoid
        preds = (probs >= threshold).astype(int)
        f1 = f1_score(labels, preds, average="macro", zero_division=0)
        return {"f1_macro": f1}
    return compute_metrics


# ── Trainer personalizado para Task 2 (multi-label) ───────────────────────────

class MultiLabelTrainer(Trainer):
    def __init__(self, pos_weight: torch.Tensor, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pos_weight = pos_weight

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels").float()
        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        outputs = model(**model_inputs)
        logits = outputs.logits
        loss_fn = torch.nn.BCEWithLogitsLoss(
            pos_weight=self.pos_weight.to(logits.device)
        )
        loss = loss_fn(logits, labels)
        return (loss, outputs) if return_outputs else loss


# ── Trainer con class weights para Tasks 1 y 3 ────────────────────────────────

class WeightedTrainer(Trainer):
    def __init__(self, class_weights: torch.Tensor, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        outputs = model(**model_inputs)
        logits = outputs.logits
        loss_fn = torch.nn.CrossEntropyLoss(
            weight=self.class_weights.to(logits.device)
        )
        loss = loss_fn(logits, labels)
        return (loss, outputs) if return_outputs else loss


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--model_name", default=MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--output_dir", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = args.output_dir or f"models/task{args.task}"
    os.makedirs(output_dir, exist_ok=True)

    print(f"Cargando tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    print(f"Cargando datos para Task {args.task}...")
    df = load_and_clean(TRAIN_PATH)

    fp16 = torch.cuda.is_available()  # False en MPS, True en CUDA/ROCm

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1_macro",
        greater_is_better=True,
        fp16=fp16,
        report_to="none",
        logging_steps=20,
    )

    if args.task == 1:
        dataset = build_task1_dataset(df, tokenizer)
        class_weights = get_class_weights_task1(df)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name, num_labels=2, ignore_mismatched_sizes=True
        )
        trainer = WeightedTrainer(
            class_weights=class_weights,
            model=model,
            args=training_args,
            train_dataset=dataset["train"],
            eval_dataset=dataset["validation"],
            data_collator=collator,
            compute_metrics=make_compute_metrics_binary(),
        )

    elif args.task == 2:
        dataset = build_task2_dataset(df, tokenizer)
        pos_weights = get_pos_weights_task2(df)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name, num_labels=3, ignore_mismatched_sizes=True
        )
        trainer = MultiLabelTrainer(
            pos_weight=pos_weights,
            model=model,
            args=training_args,
            train_dataset=dataset["train"],
            eval_dataset=dataset["validation"],
            data_collator=collator,
            compute_metrics=make_compute_metrics_multilabel(),
        )

    elif args.task == 3:
        dataset = build_task3_dataset(df, tokenizer)
        class_weights = get_class_weights_task3(df)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name, num_labels=2, ignore_mismatched_sizes=True
        )
        trainer = WeightedTrainer(
            class_weights=class_weights,
            model=model,
            args=training_args,
            train_dataset=dataset["train"],
            eval_dataset=dataset["validation"],
            data_collator=collator,
            compute_metrics=make_compute_metrics_binary(),
        )

    print(f"\nIniciando entrenamiento Task {args.task}...")
    trainer.train()

    print(f"\nGuardando mejor modelo en {output_dir}/best/")
    trainer.save_model(f"{output_dir}/best")
    tokenizer.save_pretrained(f"{output_dir}/best")
    print("Listo.")


if __name__ == "__main__":
    main()
