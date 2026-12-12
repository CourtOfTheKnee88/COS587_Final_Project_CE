import argparse
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import CrossEncoder, InputExample
from torch.utils.data import DataLoader

SEED = 59284107
MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

def set_seed(seed):
    """Set random seeds for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_training_examples(path):
    """Loads labeled passage-paragraph training examples."""
    examples = []
    positive_count = 0
    negative_count = 0

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)
            query = record["query"].strip()
            document = record["document"].strip()
            label = float(record["label"])

            if not query or not document:
                continue
            if label not in (0.0, 1.0):
                raise ValueError(f"Invalid training label: {label}")

            examples.append(InputExample(texts=[query, document], label=label))

            if label == 1.0:
                positive_count += 1
            else:
                negative_count += 1

    print("\nTraining dataset:")
    print(f"Positive examples: {positive_count}")
    print(f"Negative examples: {negative_count}")
    print(f"Total examples: {len(examples)}")

    if positive_count == 0 or negative_count == 0:
        raise ValueError(
            "Training requires both positive "
            "and negative examples."
        )

    return examples

def train_model(examples, model_name, output_path, epochs, batch_size, learning_rate, seed):
    """Fine-tune the pretrained cross-encoder."""
    set_seed(seed)

    device = ("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\nLoading model: {model_name}")
    print(f"Using device: {device}")

    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model = CrossEncoder(model_name, num_labels=1, max_length=512, device=device)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_dataloader = DataLoader(examples, shuffle=True, batch_size=batch_size, generator=generator)
    total_steps = len(train_dataloader) * epochs
    warmup_steps = math.ceil(total_steps * 0.1)

    print("\nTraining configuration:")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {learning_rate}")
    print(f"Training steps: {total_steps}")
    print(f"Warmup steps: {warmup_steps}")
    print(f"Random seed: {seed}")

    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    start_time = time.time()

    print("\nStarting fine-tuning...")

    model.fit(
        train_dataloader=train_dataloader,
        epochs=epochs,
        warmup_steps=warmup_steps,
        optimizer_params={
            "lr": learning_rate
        },
        loss_fct=torch.nn.BCEWithLogitsLoss(),
        show_progress_bar=True,
        use_amp=(device == "cuda"),
        output_path=str(output_path)
    )

    model.save(str(output_path))

    elapsed = time.time() - start_time

    metadata = {
        "base_model": model_name,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "training_examples": len(examples),
        "training_steps": total_steps,
        "warmup_steps": warmup_steps,
        "max_length": 512,
        "seed": seed,
        "device": device,
        "training_time_seconds": elapsed
    }

    metadata_path = (output_path / "training_metadata.json")

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\nFine-tuning complete.")
    print(f"Training time: {elapsed:.2f} seconds")
    print(f"Model saved to: {output_path}")
    print(f"Metadata saved to: {metadata_path}")

def main():
    parser = argparse.ArgumentParser(description="Fine-tune a COLIEE cross-encoder")

    parser.add_argument("--training-pairs", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=SEED)

    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("epochs must be positive")
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    if args.learning_rate <= 0:
        parser.error("learning-rate must be positive")

    examples = load_training_examples(args.training_pairs)

    train_model(examples=examples, model_name=args.model, output_path=args.output, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate, seed=args.seed)

if __name__ == "__main__":
    main()
    