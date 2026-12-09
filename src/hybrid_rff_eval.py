# src/hybrid_rff_eval.py
# Гибридный поиск: dense (эмбеддинги) + BM25, слияние результатов по RRF (Reciprocal Rank Fusion).
# По умолчанию возвращаем конечные TOP K = 5, кандидатные списки берём TOP 50 из каждого метода.
import json, re
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import faiss
from collections import defaultdict

ROOT = Path.cwd()
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

CHUNKS_FILE = DATA / "chunks_sentence.jsonl"
META = json.loads((DATA / "corpus_meta.json").read_text(encoding="utf-8"))
CORPUS_VEC = np.load(DATA / "corpus_vecs.npy")
KB = json.loads((DATA / "filmoskop_kb.json").read_text(encoding="utf-8"))

# параметры
TOP_K = 50           # сколько кандидатов брать из каждого метода
FINAL_K = 5          # сколько вернуть в итог
RRF_K = 60           # параметр k алгоритма RRF

# подготавливаем BM25: токенизация простая (word)
chunk_texts = []
tokenized = []
with CHUNKS_FILE.open("r", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        txt = obj.get("text","").lower()
        chunk_texts.append(txt)
        toks = re.findall(r"\w+", txt)
        tokenized.append(toks)

bm25 = BM25Okapi(tokenized)

# FAISS dense index (вектора в порядке chunk_texts)
d = CORPUS_VEC.shape[1]
index = faiss.IndexFlatIP(d)
index.add(CORPUS_VEC)

# embedder для запросов (CPU-friendly по умолчанию)
model = SentenceTransformer("intfloat/multilingual-e5-base", device="cpu")

def rrf_fuse(lists, k=RRF_K, topk=FINAL_K):
    """RRF fusion: складываем взвешенные по рангу значения 1/(k+rank)"""
    scores = defaultdict(float)
    for lst in lists:
        for rank, item in enumerate(lst, start=1):
            scores[item] += 1.0 / (k + rank)
    ranked = sorted(scores.items(), key=lambda x: -x[1])
    return [item for item, _ in ranked[:topk]]

# mapping chunk idx -> doc id
idx2doc = [int(m["doc_id"]) for m in META["items"]]

def chunk_idxs_to_unique_docs(idxs):
    seen=set(); docs=[]
    for ci in idxs:
        doc = idx2doc[int(ci)]
        if doc not in seen:
            docs.append(doc); seen.add(doc)
    return docs

queries = KB.get("queries", [])
rows = []
for qi,q in enumerate(queries):
    qtext = q["query"]
    # dense candidates
    qv = model.encode("query: " + qtext, normalize_embeddings=True)
    qv = np.asarray(qv, dtype="float32").reshape(1,-1)
    D, I = index.search(qv, TOP_K)
    dense_list = I[0].tolist()
    # bm25 candidates
    q_toks = re.findall(r"\w+", qtext.lower())
    bm = bm25.get_top_n(q_toks, range(len(chunk_texts)), n=TOP_K)
    # fuse (RRF) — объединяем по chunk index
    fused = rrf_fuse([dense_list, bm], k=RRF_K, topk=FINAL_K)
    rel = set(q.get("relevant_docs", []))
    docs_fused = chunk_idxs_to_unique_docs(fused)
    prec5 = len(set(docs_fused[:FINAL_K]) & rel) / FINAL_K if FINAL_K>0 else 0.0
    rec5 = len(set(docs_fused[:FINAL_K]) & rel) / len(rel) if rel else None
    mrr = 0.0
    for rank, ddoc in enumerate(docs_fused, start=1):
        if ddoc in rel:
            mrr = 1.0 / rank; break
    rows.append({"qid": qi, "kind": q.get("kind"), "precision@5": prec5, "recall@5": rec5 if rec5 is not None else "" , "MRR": mrr})

# агрегат
def mean(xs): return sum(xs)/len(xs) if xs else 0.0
valid = [r for r in rows if r["recall@5"] != ""]
print("Hybrid (RRF) summary on queries with relevant docs:")
print("precision@5:", mean([r["precision@5"] for r in valid]))
print("recall@5:", mean([r["recall@5"] for r in valid]))
print("MRR:", mean([r["MRR"] for r in valid]))

import csv
OUT = RESULTS / "hybrid_metrics.csv"
with OUT.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    for r in rows:
        w.writerow(r)
print("Saved to", OUT)
