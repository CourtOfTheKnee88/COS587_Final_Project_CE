"""
Builds the paragraph collections for COLIEE 2026 Task 1.

For every case file this script:
  1. finds the case's decision year (header date line, else latest year mentioned),
  2. splits the case into its numbered paragraphs,
  3. removes French sentences (bilingual cases contain a full French translation),
  4. saves the 1-3 sentences around each suppressed citation as a query context,
  5. strips the <FRAGMENT_SUPPRESSED>-style markers from the indexed text.

Outputs (in data/processed/):
  coliee_corpus.jsonl            train paragraphs (read by src/index/index.py)
  citation_contexts.jsonl        train citation contexts (query material)
  coliee_test_corpus.jsonl       test paragraphs
  citation_contexts_test.jsonl   test citation contexts

Run from the project root:
    python scripts/build_collections.py                 # train and test
    python scripts/build_collections.py --splits train  # train only
"""

import argparse
import json
import re
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import List, Optional, Tuple

from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException

DetectorFactory.seed = 0  # langdetect is random unless seeded

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed"

# split name -> (folder of case files, corpus output, contexts output)
SPLITS = {
    "train": (RAW_DIR / "task1_train_files_2026" / "cases",
              "coliee_corpus.jsonl", "citation_contexts.jsonl"),
    "test": (RAW_DIR / "task1_test_files_2026",
             "coliee_test_corpus.jsonl", "citation_contexts_test.jsonl"),
}

# How many sentences to keep before/after the sentence holding a citation.
CONTEXT_BEFORE = 1
CONTEXT_AFTER = 1
MIN_CONTEXT_WORDS = 5  # drops leftovers like "<FRAGMENT_SUPPRESSED> )"

# If less than this share of a case's text is English, the case is treated as
# French-only and its French text is kept (otherwise it would be unretrievable).
MIN_ENGLISH_SHARE = 0.25

# ---------------------------------------------------------------------------
# Paragraphs
# ---------------------------------------------------------------------------

def clean_coliee_text(text: str) -> str:
    # Normalize whitespaces but preserve the suppressed tags
    text = re.sub(r"\s+", " ", text)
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

MARKER = re.compile(r"<?\s*\b[A-Z]*(?:FRAGMENT|CITATION|REFERENCE|DATE)_SUPPRESSED(?:[A-Z_]*SUPPRESSED)*\b\s*>?")
CITE_MARKER = re.compile(r"(?:FRAGMENT|CITATION|REFERENCE)_SUPPRESSED")  # DATE_SUPPRESSED is not a citation

def strip_markers(text: str) -> str:
    return re.sub(r"\s+", " ", MARKER.sub(" ", text)).strip()

# Abbreviations that end in "." but do not end a sentence in Canadian case law.
ABBREV = r"(?:v|c|cc|s|ss|para|paras|p|pp|no|nos|art|arts|ch|al|e\.g|i\.e|cf|vol|sub|reg|regs|mr|mrs|ms|dr|j|jj|ja|jja|cj|inc|ltd|co|corp|st|f|fc|fca|scr|s\.c|r\.s\.c|sor|m|mme|me)"

def split_sentences(text: str) -> List[str]:
    # Mark abbreviation periods so the splitter ignores them, then restore.
    protected = re.sub(rf"\b({ABBREV})\.", lambda m: m.group(1) + "\x00", text, flags=re.I)
    # Single capital initials ("M. Smith", "J. Doe")
    protected = re.sub(r"\b([A-Z])\.(?=\s)", "\\1\x00", protected)
    parts = re.split(r"(?<=[.!?])\s+(?=[\"“(\[]?[A-Z0-9<])", protected)
    return [p.replace("\x00", ".").strip() for p in parts if p.strip()]

# ---------------------------------------------------------------------------
# French removal
# ---------------------------------------------------------------------------

LETTER = re.compile(r"[^\W\d_]")

def sentence_language(sentence: str, min_letters: int = 20, threshold: float = 0.80) -> Optional[str]:
    """Language code of a sentence, or None when it is too short or unclear to judge."""
    # Lowercase: ALL-CAPS headings ("LA COUR REJETTE ...") fool langdetect.
    text = MARKER.sub(" ", sentence).lower()
    if len(LETTER.findall(text)) < min_letters:
        return None
    try:
        best = detect_langs(text)[0]
    except LangDetectException:
        return None
    return best.lang if best.prob >= threshold else None


def remove_french(paragraph: str, default_lang: str = "en") -> Tuple[str, str, str]:
    """Drop the French sentences of a paragraph.

    Short or unclear sentences ("Oui, c'est exact.", "LA COUR :", "M.") take the
    language of the nearest sentence that was decided, and if the whole paragraph
    is undecided, the language of the previous paragraph (default_lang), because
    the French half of a bilingual case is one contiguous block.

    Returns (text without French, paragraph label "en"/"mixed"/"fr", last language seen).
    """
    sentences = split_sentences(paragraph)
    langs = [sentence_language(s) for s in sentences]

    for i, lang in enumerate(langs):
        if lang is None:
            before = next((langs[j] for j in range(i - 1, -1, -1) if langs[j]), None)
            after = next((langs[j] for j in range(i + 1, len(langs)) if langs[j]), None)
            langs[i] = before or after or default_lang

    kept = [s for s, lang in zip(sentences, langs) if lang != "fr"]
    if len(kept) == len(sentences):
        label = "en"
    elif kept:
        label = "mixed"
    else:
        label = "fr"
    last_lang = langs[-1] if langs else default_lang
    return " ".join(kept), label, last_lang

# ---------------------------------------------------------------------------
# Citation contexts
# ---------------------------------------------------------------------------

def citation_contexts(paragraph: str, before: int = CONTEXT_BEFORE, after: int = CONTEXT_AFTER,
                      min_words: int = MIN_CONTEXT_WORDS) -> List[str]:
    """One context per citation marker: the sentence holding the marker plus
    `before`/`after` neighbouring sentences, markers removed. Overlapping
    windows are merged so the same sentence is not used twice."""
    sentences = split_sentences(paragraph)
    hits = [i for i, s in enumerate(sentences) if CITE_MARKER.search(s)]
    windows = []
    for i in hits:
        lo, hi = max(0, i - before), min(len(sentences), i + after + 1)
        if windows and lo <= windows[-1][1]:
            windows[-1] = (windows[-1][0], hi)
        else:
            windows.append((lo, hi))

    contexts = []
    for lo, hi in windows:
        context = strip_markers(" ".join(sentences[lo:hi]))
        if len(context.split()) >= min_words:
            contexts.append(context)
    return contexts

# ---------------------------------------------------------------------------
# Case year
# ---------------------------------------------------------------------------

MONTHS = (r"(?:January|February|March|April|May|June|July|August|September|October|November|December|"
          r"janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)")
# A header line that is only a date, e.g. "May 5, 2011." or "5 mai 2011"
HEADER_DATE = re.compile(rf"^\s*(?:\d{{1,2}}\s+)?{MONTHS}\s*\d{{0,2}},?\s*((?:19|20)\d{{2}})\.?\s*$",
                         re.MULTILINE | re.IGNORECASE)
YEAR = re.compile(r"\b(19[5-9]\d|20[0-2]\d)\b")

def extract_case_year(raw_text: str, max_year: int = 2026) -> Tuple[Optional[int], Optional[str]]:
    """Return (year, source). source is 'header' or 'max_mentioned'."""
    head = raw_text.split("[1]", 1)[0]  # metadata block before paragraph [1]
    match = HEADER_DATE.search(head)
    if match:
        return int(match.group(1)), "header"
    # No explicit decision date: a case cannot mention a year after it was
    # decided, so the latest year mentioned is a tight lower bound.
    years = [int(y) for y in YEAR.findall(raw_text) if int(y) <= max_year]
    return (max(years), "max_mentioned") if years else (None, None)

def process_case(path: Path):
    raw_content = path.read_text(encoding="utf-8", errors="replace")
    year, year_source = extract_case_year(raw_content)

    paragraphs = []
    last_lang = "en"
    for paragraph_number, paragraph_text in get_paragraphs(raw_content):
        english_text, lang, last_lang = remove_french(paragraph_text, last_lang)
        paragraphs.append((paragraph_number, paragraph_text, english_text, lang))

    total_chars = sum(len(p[1]) for p in paragraphs)
    english_chars = sum(len(p[2]) for p in paragraphs)
    has_english = total_chars > 0 and english_chars / total_chars >= MIN_ENGLISH_SHARE

    records, contexts = [], []
    seen_ids = {}
    for paragraph_number, original_text, english_text, lang in paragraphs:
        source_text = english_text if has_english else original_text
        if not has_english:
            lang = "fr"
        text = strip_markers(source_text)
        if not LETTER.search(text):
            continue

        # Paragraph numbers can repeat inside a case (e.g. the French half of a
        # bilingual case restarts at [1]), so make sure every para_id is unique.
        base_id = f"{path.stem}_{paragraph_number}"
        count = seen_ids.get(base_id, 0) + 1
        seen_ids[base_id] = count
        para_id = base_id if count == 1 else f"{base_id}_{count}"

        records.append({
            "doc_id": path.name,  # e.g. "000001.txt"
            "para_id": para_id,
            "year": year,
            "year_source": year_source,
            "lang": lang,
            "text": text,
        })

        # Contexts come from the French-free text, before the markers are stripped.
        for context in citation_contexts(source_text):
            contexts.append({
                "doc_id": path.name,
                "para_id": para_id,
                "ctx_id": f"{path.stem}_c{len(contexts)}",
                "text": context,
            })

    return records, contexts

def write_jsonl(records, path: Path):
    with open(path, "w", encoding="utf-8") as out:
        for record in records:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_split(name: str, workers: int):
    data_dir, corpus_name, contexts_name = SPLITS[name]
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Task 1 {name} directory not found: {data_dir}")
    files = sorted(data_dir.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No .txt case files found in: {data_dir}")

    print(f"[{name}] {len(files)} cases, {workers} worker(s)")
    all_records, all_contexts = [], []
    with Pool(workers) as pool:
        for i, (records, contexts) in enumerate(pool.imap(process_case, files, chunksize=8), 1):
            all_records.extend(records)
            all_contexts.extend(contexts)
            if i % 500 == 0 or i == len(files):
                print(f"[{name}] {i}/{len(files)} cases, {len(all_records)} paragraphs, "
                      f"{len(all_contexts)} contexts")

    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(all_records, DEFAULT_OUTPUT_DIR / corpus_name)
    write_jsonl(all_contexts, DEFAULT_OUTPUT_DIR / contexts_name)
    print(f"[{name}] wrote {corpus_name} and {contexts_name}")

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", nargs="+", choices=sorted(SPLITS), default=["train", "test"])
    parser.add_argument("--workers", type=int, default=max(1, cpu_count() - 1),
                        help="parallel processes (language detection is slow)")
    args = parser.parse_args()
    for name in args.splits:
        build_split(name, args.workers)

if __name__ == "__main__":
    main()
