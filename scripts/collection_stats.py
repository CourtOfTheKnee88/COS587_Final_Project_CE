import json, re, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocessing.tokenize import tokenize_text

RAW = ROOT / "data/raw/task1_train_files_2026/cases"
CORPUS = ROOT / "data/processed/coliee_corpus.jsonl"
MARK = re.compile(r"^\s*\[(\d+)\]", re.M)

def show(name, cases, paras, toks, bilingual):
    print(f"{name}: cases={cases} paragraphs={paras} "
          f"tokens/case={toks/cases:.1f} tokens/para={toks/paras:.1f} bilingual={bilingual}")

# Before: raw files
cases = paras = toks = bi = 0
for f in sorted(RAW.glob("*.txt")):
    text = f.read_text(encoding="utf-8", errors="replace")
    nums = [int(n) for n in MARK.findall(text)]
    parts = MARK.split(text)[2::2] or [text]
    cases += 1; paras += len(parts); toks += len(text.split())
    bi += nums.count(1) > 1
show("Before", cases, paras, toks, bi)

# After: processed corpus
case_paras, case_toks, langs = defaultdict(int), defaultdict(int), defaultdict(set)
fr_dropped = 0
with open(CORPUS, encoding="utf-8") as fh:
    for line in fh:
        r = json.loads(line)
        d = r["doc_id"]
        case_paras[d] += 1
        case_toks[d] += len(tokenize_text(r["text"]))
        langs[d].add(r.get("lang", "en"))
        fr_dropped += r.get("lang") == "fr"
n = len(case_paras)
show("After", n, sum(case_paras.values()), sum(case_toks.values()),
     sum(1 for s in langs.values() if s & {"fr", "mixed"}))
print("French-tagged paragraphs:", fr_dropped)