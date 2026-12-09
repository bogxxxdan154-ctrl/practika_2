# src/rescore_filtered_dense.py
# Рескоринг (dense) на candidate set после фильтрации архивных разделов.
import json, re
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

ROOT = Path.cwd()
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

CHUNKS = DATA / "chunks_sentence.jsonl"
META = json.loads((DATA / "corpus_meta.json").read_text(encoding="utf-8"))["items"]
KB = json.loads((DATA / "filmoskop_kb.json").read_text(encoding="utf-8"))
CORPUS = np.load(DATA / "corpus_vecs.npy")

# те же паттерны, что были в фильтре (архив/устарело)
ARCHIVE_PATTERNS = [r"\bархив\b", r"\bустарел", r"страница не найдена", r"статья обновля", r"\bархивн", r"\bархив\W"]
arch_re = re.compile("|".join(ARCHIVE_PATTERNS), flags=re.I)

# найти doc_id, которые архивные
docs_by_id = {d["doc_id"]: d for d in KB.get("docs", [])}
archived = set()
for m in META:
    doc_id = int(m["doc_id"])
    doc = docs_by_id.get(doc_id, {})
    title = (doc.get("title") or "")
    raw = (doc.get("text") or doc.get("raw") or "")
    combined = (title + " " + raw)[:2000]
    if arch_re.search(combined):
        archived.add(doc_id)
print("Archived docs:", len(archived))

# соберём список keep_idxs (как в фильтре)
keep_idxs = []
with CHUNKS.open("r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        obj = json.loads(line)
        if int(obj["doc_id"]) in archived:
            continue
        keep_idxs.append(i)

print("Chunks before:", CORPUS.shape[0], "after filter:", len(keep_idxs))
if not keep_idxs:
    raise SystemExit("Нет чанков после фильтрации")

# построим FAISS на отфильтрованных векторах
filtered = CORPUS[keep_idxs]
d = filtered.shape[1]
index = faiss.IndexFlatIP(d)
index.add(filtered)
print("Filtered index ntotal:", index.ntotal)

# BM25 подготовка (локально)
import re
chunk_texts = [json.loads(l)["text"] for l in CHUNKS.open(encoding="utf-8")]
from rank_bm25 import BM25Okapi
tokenized = [re.findall(r"\w+", t.lower()) for t in chunk_texts]
bm25 = BM25Okapi(tokenized)

# embedder для запросов
embedder = SentenceTransformer("intfloat/multilingual-e5-base", device="cpu")

# параметры
DENSE_N = 50
BM25_N = 50
FINAL_K = 5

# mapping filtered pos -> original chunk idx
filtered_pos_to_chunk = {pos: keep_idxs[pos] for pos in range(len(keep_idxs))}
orig_meta = META

def chunk_idxs_to_unique_docs(filtered_idxs):
    seen=set(); docs=[]
    for fi in filtered_idxs:
        orig_ci = filtered_pos_to_chunk[int(fi)]
        docid = int(orig_meta[orig_ci]["doc_id"])
        if docid not in seen:
            docs.append(docid); seen.add(docid)
    return docs

rows=[]
queries = KB.get("queries", [])
for qi,q in enumerate(queries):
    qtext = q["query"]
    # dense candidates (по фильтрованному индексу)
    qv = embedder.encode("query: " + qtext, normalize_embeddings=True)
    qv = np.asarray(qv, dtype="float32").reshape(1,-1)
    D, I = index.search(qv, DENSE_N)
    dense_filtered_idxs = I[0].tolist()  # это позиции внутри filtered
    # переведём их в оригинальные chunk idxs
    dense_orig = [filtered_pos_to_chunk[i] for i in dense_filtered_idxs]
    # bm25 на всей коллекции — возьмём BM25_N, потом отфильтруем архивные документы out
    toks = re.findall(r"\w+", qtext.lower())
    bm = bm25.get_top_n(toks, range(len(chunk_texts)), n=BM25_N)
    # оставим bm, которые не относятся к архивным doc_id
    bm_filtered = [ci for ci in bm if int(META[ci]["doc_id"]) not in archived]
    # union candidates (оригинальные chunk idxs)
    cand = list(dict.fromkeys(dense_orig + bm_filtered))
    if not cand:
        rows.append({"qid":qi,"precision@5":0.0,"recall@5":"","MRR":0.0})
        continue
    # точный пересчёт cosine по полным векторам для этих кандидатов
    cand_vecs = np.ascontiguousarray(CORPUS[cand], dtype="float32")
    sims = (cand_vecs @ qv.T).reshape(-1)
    order = sims.argsort()[::-1][:FINAL_K]
    top_chunk_idxs = [cand[i] for i in order]
    top_docs = []
    seen=set()
    for ci in top_chunk_idxs:
        docid = int(META[ci]["doc_id"])
        if docid not in seen:
            top_docs.append(docid); seen.add(docid)
    rel = set(q.get("relevant_docs", []))
    prec5 = len(set(top_docs[:FINAL_K]) & rel) / FINAL_K if FINAL_K>0 else 0.0
    rec5 = len(set(top_docs[:FINAL_K]) & rel) / len(rel) if rel else ""
    mrr=0.0
    for rnk,dd in enumerate(top_docs, start=1):
        if dd in rel:
            mrr=1.0/rnk; break
    rows.append({"qid":qi,"precision@5":prec5,"recall@5":rec5,"MRR":mrr})

# агрегат
vals=[r for r in rows if r["recall@5"]!=""]
mean=lambda xs: sum(xs)/len(xs) if xs else 0.0
print("Filtered-rescore summary:")
print("precision@5:", mean([r["precision@5"] for r in vals]))
print("recall@5:", mean([float(r["recall@5"]) for r in vals]))
print("MRR:", mean([r["MRR"] for r in vals]))

import csv
OUT=RESULTS/"filtered_rescore_metrics.csv"
with OUT.open("w", newline="", encoding="utf-8") as f:
    w=csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    for r in rows: w.writerow(r)
print("Saved to", OUT)
