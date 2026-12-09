# src/rerank_eval.py
# Реранкинг top‑N кандидатов от dense индекса с помощью Cross‑Encoder
# Настройки: MODEL_NAME (можно заменить), N_CAND — сколько кандидатов взять для реранка,
# FINAL_K — сколько вернуть и оценивать.
import json, re
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from collections import defaultdict

ROOT = Path.cwd()
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# Файлы, ожидаемые в data/
CHUNKS_FILE = DATA / "chunks_sentence.jsonl"
META = json.loads((DATA / "corpus_meta.json").read_text(encoding="utf-8"))
CORPUS_VEC = np.load(DATA / "corpus_vecs.npy")
KB = json.loads((DATA / "filmoskop_kb.json").read_text(encoding="utf-8"))

# Параметры эксперимента
MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # по умолчанию, лёгкий reranker
N_CAND = 50        # candidates from FAISS to rerank
FINAL_K = 5        # final top-K to return and evaluate
BATCH = 32         # batch size для CrossEncoder.predict

# Загружаем тексты чанков в память (нужно для формирование пар)
chunk_texts = []
with CHUNKS_FILE.open("r", encoding="utf-8") as f:
    for line in f:
        chunk_texts.append(json.loads(line)["text"])

# Строим/используем FAISS (векторы в порядке chunk_texts)
d = CORPUS_VEC.shape[1]
index = faiss.IndexFlatIP(d)
index.add(CORPUS_VEC)

# Модель для кодирования запросов (для dense search)
embedder = SentenceTransformer("intfloat/multilingual-e5-base", device="cpu")
# CrossEncoder для точной оценки пары (query, chunk)
reranker = CrossEncoder(MODEL_NAME, device="cpu")

# маппинг chunk idx -> doc id
idx2doc = [int(m["doc_id"]) for m in META["items"]]

def chunk_idxs_to_unique_docs(idxs):
    seen=set(); docs=[]
    for ci in idxs:
        doc = idx2doc[int(ci)]
        if doc not in seen:
            docs.append(doc); seen.add(doc)
    return docs

# Берём запросы
queries = KB.get("queries", [])

rows = []
for qi, q in enumerate(queries):
    qtext = q["query"]
    # 1) dense top N
    qv = embedder.encode("query: " + qtext, normalize_embeddings=True)
    qv = np.asarray(qv, dtype="float32").reshape(1, -1)
    D, I = index.search(qv, N_CAND)
    cand_idxs = I[0].tolist()    # список индексов чанков

    # 2) формируем пары (query, chunk_text) для reranker
    pairs = [(qtext, chunk_texts[idx]) for idx in cand_idxs]

    # 3) предсказываем скор для каждой пары батчами
    scores = reranker.predict(pairs, batch_size=BATCH)
    # сопоставляем и сортируем по score
    scored = list(zip(cand_idxs, scores))
    scored.sort(key=lambda x: -x[1])
    reranked_idxs = [ci for ci, sc in scored][:FINAL_K]

    # 4) переводим в уникальные doc ids и считаем метрики
    rel = set(q.get("relevant_docs", []))
    docs_reranked = chunk_idxs_to_unique_docs(reranked_idxs)
    prec5 = len(set(docs_reranked[:FINAL_K]) & rel) / FINAL_K if FINAL_K>0 else 0.0
    rec5 = len(set(docs_reranked[:FINAL_K]) & rel) / len(rel) if rel else None
    # MRR
    mrr = 0.0
    for rank, dd in enumerate(docs_reranked, start=1):
        if dd in rel:
            mrr = 1.0/rank; break

    rows.append({"qid": qi, "kind": q.get("kind"), "precision@5": prec5, "recall@5": rec5 if rec5 is not None else "", "MRR": mrr})

# агрегируем по валидным (исключая gap)
def mean(xs): return sum(xs)/len(xs) if xs else 0.0
valid = [r for r in rows if r["recall@5"] != ""]
print("Reranker summary:")
print("precision@5:", mean([r["precision@5"] for r in valid]))
print("recall@5:", mean([r["recall@5"] for r in valid]))
print("MRR:", mean([r["MRR"] for r in valid]))

# сохранить per-query результаты
import csv
OUT = RESULTS / "rerank_metrics.csv"
with OUT.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    for r in rows:
        w.writerow(r)
print("Saved to", OUT)
