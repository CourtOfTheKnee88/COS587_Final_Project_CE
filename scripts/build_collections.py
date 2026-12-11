import json
import re
from pathlib import Path
from typing import List, Optional, Tuple
from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "raw" / "task1_train_files_2026" / "cases"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed"

DetectorFactory.seed = 0

if not DEFAULT_DATA_DIR.is_dir():
    raise FileNotFoundError(f"Task 1 training corpus directory not found: {DEFAULT_DATA_DIR}")

all_files = sorted(path for path in DEFAULT_DATA_DIR.glob("*.txt"))
if not all_files:
    raise FileNotFoundError(f"No .txt case files found in the training corpus directory: {DEFAULT_DATA_DIR}")

def clean_coliee_text(text: str) -> str:
    # Normalize whitespaces but preserve the suppressed tags
    text = re.sub(r'\s+', ' ', text)

    return text.strip()

def get_paragraphs(text: str) -> List[Tuple[int, str]]:
    paragraph_markers = list(
        re.finditer(r"(?m)^[ \t]*\[[ \t]*(\d+)[ \t]*\][ \t]*(?:\r?\n|$)", text)
    )
    paragraphs = []

    for index, marker in enumerate(paragraph_markers):
        end = paragraph_markers[index + 1].start() if index + 1 < len(paragraph_markers) else len(text)
        paragraph_text = clean_coliee_text(text[marker.end():end])
        if paragraph_text:
            paragraphs.append((int(marker.group(1)), paragraph_text))

    return paragraphs

ABBREV = r"(?:v|c|cc|s|ss|para|paras|p|pp|no|nos|art|arts|ch|al|e\.g|i\.e|cf|vol|sub|reg|regs|mr|mrs|ms|dr|j|jj|ja|jja|cj|inc|ltd|co|corp|st|f|fc|fca|scr|s\.c|r\.s\.c|sor|m|mme|me)"

def split_sentences(text):
    # Mark abbreviation periods so the splitter ignores them, then restore.
    protected = re.sub(rf"\b({ABBREV})\.", lambda m: m.group(1) + "\x00", text, flags=re.I)
    # Single capital initials ("M. Smith", "J. Doe") and section numbers like "s. 7"
    protected = re.sub(r"\b([A-Z])\.(?=\s)", "\\1\x00", protected)
    parts = re.split(r"(?<=[.!?])\s+(?=[\"“(\[]?[A-Z0-9<])", protected)
    return [p.replace("\x00", ".").strip() for p in parts if p.strip()]

def detect_french(text, target_lang="fr"):
  # Split text into sentences while keeping whitespace/punctuation intact
  chunks = split_sentences(text)
  french_chunks = []

  for chunk in chunks:
    try:
      # Detect the language of the chunk
      if detect(chunk.lower()) == target_lang:
        french_chunks.append("")
      else:
        french_chunks.append(chunk)
    except LangDetectException:
      # Handles short strings, numbers, or punctuation-only chunks
      french_chunks.append(chunk)

  return " ".join(french_chunks)

MONTHS = (r"(?:January|February|March|April|May|June|July|August|September|October|November|December|"
          r"janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)")
# A header line that is only a date, e.g. "May 5, 2011." or "5 mai 2011"
HEADER_DATE = re.compile(rf"^\s*(?:\d{{1,2}}\s+)?{MONTHS}\s*\d{{0,2}},?\s*((?:19|20)\d{{2}})\.?\s*$",
                         re.MULTILINE | re.IGNORECASE)
YEAR = re.compile(r"\b(19[5-9]\d|20[0-2]\d)\b")

def extract_case_year(raw_text, max_year=2026):
    """Return (year, source). source is 'header' or 'max_mentioned'."""
    head = raw_text.split("[1]", 1)[0]          # metadata block before paragraph [1]
    m = HEADER_DATE.search(head)
    if m:
        return int(m.group(1)), "header"
    # No explicit decision date: a case cannot mention a year after it was
    # decided, so the latest year mentioned is a tight lower bound.
    years = [int(y) for y in YEAR.findall(raw_text) if int(y) <= max_year]
    return (max(years), "max_mentioned") if years else (None, None)

# Setting up documents as structured JSONs
collection_documents = []

for filename in all_files:
    with open(filename, "r", encoding="utf-8") as f:
        raw_content = f.read()
        
    case_date = extract_case_year(filename, max_year=2026)
    language = detect_french(paragraph_text)

    for paragraph_number, paragraph_text in get_paragraphs(raw_content):
        collection_documents.append({
            "doc_id": filename.name, # e.g. "000001.txt"
            "para_id": f"{filename.stem}_{paragraph_number}",
            "date": case_date,
            "text": paragraph_text,
            "lang": language
        })

# Export to a JSONL file format
DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
with open(DEFAULT_OUTPUT_DIR / "coliee_corpus.jsonl", "w", encoding="utf-8") as out:
    for doc in collection_documents:
        out.write(json.dumps(doc) + "\n")
