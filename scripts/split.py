import random
from pathlib import Path
import json

SEED = 59284107

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "splits"
LABELS = REPO_ROOT / "data" / "raw" / "task1_train_files_2026" / "clean_task1_train_labels_2026.json"

def main():
    random.seed(SEED)
    
    with open(LABELS, encoding="utf-8") as f:
        qids = sorted(json.load(f))          # 2,001 query ids like "008447.txt"
    random.shuffle(qids)

    split_index = int(len(qids) * 0.8)
    
    train_ids = qids[:split_index]
    val_ids = qids[split_index:]

    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(DEFAULT_OUTPUT_DIR / "train_qids.txt", "w") as file:
        file.write("\n".join(train_ids) + "\n")

    with open(DEFAULT_OUTPUT_DIR / "val_qids.txt", "w") as file:
        file.write("\n".join(val_ids) + "\n")

if __name__ == "__main__":
    main()
