# src/evaluate_semantic_correctness.py
# Семантическая оценка correctness: cosine(answer_emb, gold_emb) >= THRESHOLD
import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
import math

ROOT = Path.cwd()
RES = ROOT / "results"
INFILE = RES / "final_evaluation.jsonl"
OUTCSV = RES / "final_eval_semantic.csv"

THRESHOLD = 0.80  # порог семантической близости для "correct"

if not INFILE.exists():
    raise SystemExit(f"{INFILE} not found")

# модель для эмбеддингов (multilingual-e5-base)
model = SentenceTransformer("intfloat/multilingual-e5-base", device="cpu")

rows = []
with INFILE.open(encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        qid = r["qid"]
        kind = r.get("kind","")
        answer = r.get("answer","") or ""
        gold = r.get("gold","") or ""
        # если gold пустой — пропускаем semantic check
        if not gold.strip():
            sem_sim = None
            sem_corr = ""
        else:
            a_emb = model.encode("query: " + answer, normalize_embeddings=True)
            g_emb = model.encode("passage: " + gold, normalize_embeddings=True)
            # cosine
            cos = float(np.dot(a_emb, g_emb))
            sem_sim = cos
            sem_corr = 1 if cos >= THRESHOLD else 0
        rows.append({
            "qid": qid, "kind": kind, "answer": answer, "gold": gold,
            "semantic_similarity": "" if sem_sim is None else f"{sem_sim:.4f}",
            "semantic_correct": sem_corr
        })

# агрегация
def mean(xs): return sum(xs)/len(xs) if xs else 0.0
valid = [r for r in rows if r["semantic_similarity"]!=""]
overall_semantic_correct = mean([r["semantic_correct"] for r in valid])
by_kind = {}
for r in rows:
    k = r["kind"]
    by_kind.setdefault(k, []).append(r)
print(f"Semantic correctness (threshold={THRESHOLD}): {overall_semantic_correct:.3f} on {len(valid)} evaluated pairs")
for k, items in by_kind.items():
    vals = [int(i["semantic_correct"]) for i in items if i["semantic_similarity"]!=""]
    if vals:
        print(f"  {k}: n={len(items)} semantic_correct={mean(vals):.3f}")
    else:
        print(f"  {k}: n={len(items)} semantic_correct=NA")

# сохранить CSV (ограничить поля)
import csv
with OUTCSV.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["qid","kind","semantic_similarity","semantic_correct"])
    w.writeheader()
    for r in rows:
        w.writerow({"qid": r["qid"], "kind": r["kind"],
                    "semantic_similarity": r["semantic_similarity"],
                    "semantic_correct": r["semantic_correct"]})
print("Saved semantic evaluation to", OUTCSV)
