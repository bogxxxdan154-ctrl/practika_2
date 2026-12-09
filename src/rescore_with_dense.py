# src/rescore_with_dense.py
# Быстрый эксперимент: для каждого запроса берем кандидатов = dense_topN U BM25_topN,
# затем пересчитываем точную cosine similarity (по полным float32 векторам) только для
# этих кандидатов и выбираем top-K. Это дешевле, чем cross-encoder, и часто поднимает релевантный документ.
import json, re
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import faiss
from collections import defaultdict

ROOT=Path.cwd()
DATA=ROOT/"data"
RESULTS=ROOT/"results"
RESULTS.mkdir(exist_ok=True)

CHUNKS_FILE = DATA/"chunks_sentence.jsonl"
META = json.loads((DATA/"corpus_meta.json").read_text(encoding="utf-8"))["items"]
CORPUS = np.load(DATA/"corpus_vecs.npy")           # float32, normalized
KB = json.loads((DATA/"filmoskop_kb.json").read_text(encoding="utf-8"))
queries = KB["queries"]

# параметры
DENSE_N = 50      # сколько взять из dense
BM25_N = 50       # сколько взять из BM25
FINAL_K = 5

# подготовка BM25
chunk_texts=[]
tokenized=[]
with CHUNKS_FILE.open(encoding="utf-8") as f:
    for line in f:
        t=json.loads(line)["text"].lower()
        chunk_texts.append(t)
        tokenized.append(re.findall(r"\w+", t))
bm25 = BM25Okapi(tokenized)

# dense index
d = CORPUS.shape[1]
index = faiss.IndexFlatIP(d)
index.add(CORPUS)

# embedder для запросов
embedder = SentenceTransformer("intfloat/multilingual-e5-base", device="cpu")

# map chunk idx -> doc_id
idx2doc = [int(m["doc_id"]) for m in META]

def unique_docs_from_chunk_idxs(idxs):
    seen=set(); docs=[]
    for ci in idxs:
        doc=idx2doc[int(ci)]
        if doc not in seen:
            docs.append(doc); seen.add(doc)
    return docs

rows=[]
for qi,q in enumerate(queries):
    qtext=q["query"]
    # dense candidates
    qv = embedder.encode("query: "+qtext, normalize_embeddings=True)
    qv = np.asarray(qv, dtype="float32").reshape(1,-1)
    D,I = index.search(qv, DENSE_N)
    dense_idxs = I[0].tolist()
    # bm25 candidates
    toks = re.findall(r"\w+", qtext.lower())
    bm = bm25.get_top_n(toks, range(len(chunk_texts)), n=BM25_N)
    # union candidates
    cand = list(dict.fromkeys(dense_idxs + bm))  # preserve order, unique
    # compute exact cosine on these candidates using precomputed normalized vectors (inner product)
    cand_vecs = CORPUS[cand]                     # shape (m, d)
    sims = (cand_vecs @ qv.T).reshape(-1)        # inner product == cosine (normalized)
    # get top FINAL_K by sims
    order = sims.argsort()[::-1][:FINAL_K]
    top_chunk_idxs = [cand[i] for i in order]
    top_docs = unique_docs_from_chunk_idxs(top_chunk_idxs)
    # metrics
    rel=set(q.get("relevant_docs",[]))
    prec5 = len(set(top_docs[:FINAL_K]) & rel)/FINAL_K if FINAL_K>0 else 0.0
    rec5 = len(set(top_docs[:FINAL_K]) & rel)/len(rel) if rel else ""
    # mrr
    mrr=0.0
    for rank,dd in enumerate(top_docs, start=1):
        if dd in rel:
            mrr=1.0/rank; break
    rows.append({"qid":qi,"kind":q.get("kind"),"precision@5":prec5,"recall@5":rec5,"MRR":mrr})

# агрегат
vals=[r for r in rows if r["recall@5"]!=""]
mean = lambda xs: sum(xs)/len(xs) if xs else 0.0
print("Rescore(dense) summary:")
print("precision@5:", mean([r["precision@5"] for r in vals]))
print("recall@5:", mean([float(r["recall@5"]) for r in vals]))
print("MRR:", mean([r["MRR"] for r in vals]))

# сохранить результаты
import csv
OUT=RESULTS/"rescore_dense_metrics.csv"
with OUT.open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
    w.writeheader()
    for r in rows: w.writerow(r)
print("Saved to", OUT)
