#!/usr/bin/env python3
"""
train_magic.py

Fine-tune a causal language model on the provided `Magic-Base-Data.json` dataset,
evaluate perplexity and exact-match on a held-out test set, and compare against
reference models (`gpt2`, `distilgpt2`).

Usage examples are printed by `--help` and reproduced in README.md.
"""
import argparse
import json
import math
import os
from pathlib import Path
from typing import List

import numpy as np
import torch

from datasets import load_dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


def load_magic_dataset(path: str, text_field: str = "text"):
    # load json of objects with `input` and `output` fields
    d = load_dataset("json", data_files=path)
    ds = d["train"]

    def format_example(ex):
        q = ex.get("input", "")
        a = ex.get("output", "")
        # format as single sequence for causal LM
        text = f"Q: {q}\nA: {a} \n"
        return {"text": text, "answer": a, "question": q}

    ds = ds.map(lambda ex: format_example(ex), remove_columns=ds.column_names)
    # small default split
    ds = ds.train_test_split(test_size=0.05, seed=42)
    return ds


def tokenize_function(examples, tokenizer, max_length=512):
    return tokenizer(examples["text"], truncation=True, max_length=max_length)


def compute_perplexity(eval_loss: float) -> float:
    try:
        return float(math.exp(eval_loss))
    except Exception:
        return float("inf")


def exact_match_score(preds: List[str], refs: List[str]) -> float:
    match = 0
    for p, r in zip(preds, refs):
        if p.strip() == r.strip():
            match += 1
    return match / len(refs) if refs else 0.0


def generate_answers(model, tokenizer, prompts: List[str], device: torch.device, max_new_tokens=128):
    model.to(device)
    model.eval()
    answers = []
    for p in prompts:
        input_ids = tokenizer(p, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            out = model.generate(input_ids, max_new_tokens=max_new_tokens, do_sample=False)
        decoded = tokenizer.decode(out[0], skip_special_tokens=True)
        # Extract after the last 'A:'
        if "A:" in decoded:
            ans = decoded.split("A:")[-1].strip()
        else:
            ans = decoded
        answers.append(ans)
    return answers


def evaluate_model_generation(model_name_or_path: str, tokenizer, prompts: List[str], refs: List[str], device, max_new_tokens=128):
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path)
    preds = generate_answers(model, tokenizer, prompts, device, max_new_tokens=max_new_tokens)
    em = exact_match_score(preds, refs)
    return {"exact_match": em, "preds": preds}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="Magic-Base-Data.json", help="Path to JSON dataset")
    parser.add_argument("--model_name", type=str, default="gpt2", help="Base model to fine-tune")
    parser.add_argument("--output_dir", type=str, default="./magic_finetuned", help="Where to save the trained model")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dry_run", action="store_true", help="Run tiny dry-run for quick checks")
    parser.add_argument("--limit_eval_samples", type=int, default=200, help="Limit number of eval samples for generation metrics")
    args = parser.parse_args()

    dataset_path = args.dataset
    print(f"Loading dataset from {dataset_path}...")
    ds = load_magic_dataset(dataset_path)
    print(ds)

    if args.dry_run:
        # reduce sizes
        ds["train"] = ds["train"].select(range(min(64, len(ds["train"]))))
        ds["test"] = ds["test"].select(range(min(32, len(ds["test"]))))

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Tokenizing dataset...")
    tok = lambda ex: tokenize_function(ex, tokenizer, max_length=args.max_length)
    tokenized = ds.map(tok, batched=True, remove_columns=ds["train"].column_names)

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        evaluation_strategy="epoch",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        save_total_limit=2,
        save_strategy="epoch",
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        push_to_hub=False,
    )

    print(f"Loading model {args.model_name}...")
    model = AutoModelForCausalLM.from_pretrained(args.model_name)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    print("Starting training...")
    trainer.train()

    print("Saving model...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print("Evaluating perplexity on eval set...")
    eval_res = trainer.evaluate()
    eval_loss = eval_res.get("eval_loss", None)
    perplexity = compute_perplexity(eval_loss) if eval_loss is not None else None
    print(f"Eval loss: {eval_loss}, Perplexity: {perplexity}")

    # Generation-based metrics (exact match) on a subset
    test_ds = ds["test"]
    n_eval = min(len(test_ds), args.limit_eval_samples)
    examples = test_ds.select(range(n_eval))
    prompts = [f"Q: {ex['question']}\nA:" for ex in examples]
    refs = [ex["answer"] for ex in examples]

    device = torch.device(args.device)

    print("Generating answers from fine-tuned model for EM score...")
    finetuned = AutoModelForCausalLM.from_pretrained(args.output_dir)
    finetuned_preds = generate_answers(finetuned, tokenizer, prompts, device)
    em_finetuned = exact_match_score(finetuned_preds, refs)
    print(f"Fine-tuned exact-match (n={n_eval}): {em_finetuned:.4f}")

    # Compare against reference models
    baselines = ["gpt2", "distilgpt2"]
    baseline_results = {}
    for b in baselines:
        try:
            print(f"Evaluating baseline model {b} (generation)...")
            # Use the same tokenizer for prompt encoding
            br = evaluate_model_generation(b, tokenizer, prompts, refs, device)
            baseline_results[b] = {"exact_match": br["exact_match"]}
            print(f"Baseline {b} exact-match: {br['exact_match']:.4f}")
        except Exception as e:
            print(f"Baseline {b} evaluation failed: {e}")

    # Save metrics
    metrics = {
        "eval_loss": eval_loss,
        "perplexity": perplexity,
        "finetuned_exact_match": em_finetuned,
        "baseline_exact_match": baseline_results,
    }
    metrics_path = os.path.join(args.output_dir, "metrics.json")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved metrics to {metrics_path}")
    print("Done.")


if __name__ == "__main__":
    main()
