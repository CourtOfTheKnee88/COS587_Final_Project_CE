import random
from pathlib import Path

SEED = 59284107

REPO_ROOT = Path(__file__).resolve().parents[1]
CASE_DIR = REPO_ROOT / "data" / "raw" / "task1_train_files_2026" / "cases"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "splits"

def main():
    random.seed(SEED)
    
    txt_files = sorted(file.name for file in CASE_DIR.glob("*.txt"))
    random.shuffle(txt_files)

    split_index = int(len(txt_files) * 0.8)
    
    train_ids = txt_files[:split_index]
    val_ids = txt_files[split_index:]

    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(DEFAULT_OUTPUT_DIR / "train_qids.txt", "w") as file:
        file.write("\n".join(train_ids))

    with open(DEFAULT_OUTPUT_DIR / "val_qids.txt", "w") as file:
        file.write("\n".join(val_ids))

if __name__ == "__main__":
    main()
