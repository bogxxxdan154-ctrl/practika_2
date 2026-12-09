# src/build_faiss_and_eval.py
# Построение FAISS IndexFlatIP и базовая оценка: precision@K, recall@K, MRR
import json
import numpy as np
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer
import torch
from collections import defaultdict

ROOT = Path.cwd()
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

CORPUS_VEC = DATA / "corpus_vecs.npy"
META = DATA / "corpus_meta.json"
KB = DATA / "filmoskop_kb.json"
OUT_CSV = RESULTS / "baseline_metrics.csv"

K_LIST = [1, 3, 5, 10, 20]
TOP_K = max(K_LIST)

meta = json.loads(META.read_text(encoding="utf-8"))["items"]
corpus = np.load(CORPUS_VEC)
kb = json.loads(open(KB, encoding="utf-8").read())
queries = kb.get("queries", [])

idx2doc = [int(m["doc_id"]) for m in meta]

d = corpus.shape[1]
index = faiss.IndexFlatIP(d)
index.add(corpus)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer("intfloat/multilingual-e5-base", device=device)

q_texts = ["query: " + q["query"] for q in queries]
q_embs = model.encode(q_texts, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
q_embs = np.ascontiguousarray(q_embs.astype("float32"))

D, I = index.search(q_embs, TOP_K)

def unique_docs_from_chunk_idxs(arr):
    docs = []
    seen = set()
    for ci in arr:
        doc = idx2doc[int(ci)]
        if doc not in seen:
            docs.append(doc)
            seen.add(doc)
    return docs

def precision_at_k(got_docs, relevant, k):
    if not got_docs:
        return 0.0
    hit = len(set(got_docs[:k]) & set(relevant))
    return hit / k

def recall_at_k(got_docs, relevant, k):
    if not relevant:
        return None
    hit = len(set(got_docs[:k]) & set(relevant))
    return hit / len(relevant)

def mrr(got_docs, relevant):
    for rank, doc in enumerate(got_docs, start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0

rows = []
for qi, q in enumerate(queries):
    rel = set(q.get("relevant_docs", []))
    retrieved_chunk_idxs = I[qi].tolist()
    retrieved_docs = unique_docs_from_chunk_idxs(retrieved_chunk_idxs)
    row = {"qid": qi, "query": q["query"], "kind": q["kind"], "n_rel": len(rel)}
    for k in K_LIST:
        p = precision_at_k(retrieved_docs, rel, k) if len(retrieved_docs)>0 else 0.0
        r = recall_at_k(retrieved_docs, rel, k)
        row[f"precision@{k}"] = p
        row[f"recall@{k}"] = r if r is not None else ""
    row["MRR"] = mrr(retrieved_docs, rel)
    rows.append(row)

def mean(values):
    return sum(values)/len(values) if values else 0.0

summary = {}
for k in K_LIST:
    precisions = [r[f"precision@{k}"] for r in rows if r["n_rel"]>0]
    recalls = [r[f"recall@{k}"] for r in rows if r["n_rel"]>0 and r[f"recall@{k}"] != ""]
    summary[f"precision@{k}"] = mean(precisions)
    summary[f"recall@{k}"] = mean(recalls)

summary["MRR"] = mean([r["MRR"] for r in rows])

by_kind = defaultdict(list)
for r in rows:
    by_kind[r["kind"]].append(r)

kind_stats = {}
for kind, items in by_kind.items():
    ks = {}
    ks["count"] = len(items)
    ks["MRR"] = mean([i["MRR"] for i in items])
    for k in K_LIST:
        ks[f"precision@{k}"] = mean([i[f"precision@{k}"] for i in items if i["n_rel"]>0])
        recs = [i[f"recall@{k}"] for i in items if i["n_rel"]>0 and i[f"recall@{k}"]!=""]
        ks[f"recall@{k}"] = mean(recs)
    kind_stats[kind] = ks

print("=== OVERALL SUMMARY ===")
for k in K_LIST:
    print(f"precision@{k}: {summary[f'precision@{k}']:.3f}   recall@{k}: {summary[f'recall@{k}']:.3f}")
print(f"MRR: {summary['MRR']:.3f}")
print()
print("=== BY KIND ===")
for kind, ks in kind_stats.items():
    print(f"{kind}: count={ks['count']} MRR={ks['MRR']:.3f} precision@5={ks['precision@5']:.3f} recall@5={ks['recall@5']:.3f}")

import csv
with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    for r in rows:
        writer.writerow(r)

print("Per-query results saved to", OUT_CSV)
