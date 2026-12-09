# src/rerank_on_hybrid_candidates.py
# Реранк поверх hybrid candidate set: dense top N + BM25 top N -> RRF -> CrossEncoder rerank
# Русские комментарии: собираем кандидатов из двух методов, сливаем RRF, затем реранк.
import json, re
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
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

# Параметры (модифицируй для быстрых тестов: N_CAND=20)
N_CAND = 50        # кандидатов от каждого метода (dense и BM25)
FINAL_K = 5        # сколько вернуть в итог
RRF_K = 60         # параметр RRF
BATCH = 32         # batch для CrossEncoder.predict
CROSS_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # лёгкий reranker

# Загружаем чанки и токенизации для BM25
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

# FAISS dense index
d = CORPUS_VEC.shape[1]
index = faiss.IndexFlatIP(d)
index.add(CORPUS_VEC)

# модели
embedder = SentenceTransformer("intfloat/multilingual-e5-base", device="cpu")
reranker = CrossEncoder(CROSS_MODEL, device="cpu")

# mapping chunk idx -> doc id
idx2doc = [int(m["doc_id"]) for m in META["items"]]

def rrf_fuse(lists, k=RRF_K, topk=FINAL_K):
    from collections import defaultdict
    scores = defaultdict(float)
    for lst in lists:
        for rank, item in enumerate(lst, start=1):
            scores[item] += 1.0 / (k + rank)
    ranked = sorted(scores.items(), key=lambda x: -x[1])
    return [item for item, _ in ranked[:topk]]

def chunk_idxs_to_unique_docs(idxs):
    seen=set(); docs=[]
    for ci in idxs:
        doc = idx2doc[int(ci)]
        if doc not in seen:
            docs.append(doc); seen.add(doc)
    return docs

queries = KB.get("queries", [])
rows = []

for qi, q in enumerate(queries):
    qtext = q["query"]
    # dense candidates
    qv = embedder.encode("query: " + qtext, normalize_embeddings=True)
    qv = np.asarray(qv, dtype="float32").reshape(1,-1)
    D, I = index.search(qv, N_CAND)
    dense_list = I[0].tolist()
    # bm25 candidates
    q_toks = re.findall(r"\w+", qtext.lower())
    bm_list = bm25.get_top_n(q_toks, range(len(chunk_texts)), n=N_CAND)
    # union (preserve order per list) -> make combined list of unique chunk idxs for RRF
    # for RRF we use the ranked lists as-is
    fused_rrf = rrf_fuse([dense_list, bm_list], k=RRF_K, topk=min(len(dense_list)+len(bm_list), N_CAND))
    # Now we will rerank the fused candidate set with CrossEncoder; but CrossEncoder expects pairs
    # We will rerank a larger candidate set (e.g., top N from RRF or union) — to be safe take union
    union_set = list(dict.fromkeys(dense_list + bm_list))  # preserve order
    # take up to 200 candidates to rerank to be safe (but we will restrict for speed)
    candidate_subset = union_set[:200]
    pairs = [(qtext, chunk_texts[idx]) for idx in candidate_subset]
    scores = reranker.predict(pairs, batch_size=BATCH)
    scored = list(zip(candidate_subset, scores))
    scored.sort(key=lambda x: -x[1])
    reranked_topk = [ci for ci, sc in scored][:FINAL_K]

    rel = set(q.get("relevant_docs", []))
    docs_reranked = chunk_idxs_to_unique_docs(reranked_topk)
    prec5 = len(set(docs_reranked[:FINAL_K]) & rel) / FINAL_K if FINAL_K>0 else 0.0
    rec5 = len(set(docs_reranked[:FINAL_K]) & rel) / len(rel) if rel else None
    mrr = 0.0
    for rank, dd in enumerate(docs_reranked, start=1):
        if dd in rel:
            mrr = 1.0/rank; break
    rows.append({"qid": qi, "kind": q.get("kind"), "precision@5": prec5, "recall@5": rec5 if rec5 is not None else "", "MRR": mrr})

# агрегируем и печатаем
def mean(xs): return sum(xs)/len(xs) if xs else 0.0
valid = [r for r in rows if r["recall@5"] != ""]
print("Hybrid-candidate + rerank summary:")
print("precision@5:", mean([r["precision@5"] for r in valid]))
print("recall@5:", mean([r["recall@5"] for r in valid]))
print("MRR:", mean([r["MRR"] for r in valid]))

# сохранить
import csv
OUT = RESULTS / "hybrid_then_rerank_metrics.csv"
with OUT.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    for r in rows:
        w.writerow(r)
print("Saved to", OUT)
