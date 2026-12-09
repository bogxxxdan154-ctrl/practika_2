# src/evaluate_final.py
# Итоговая автоматическая оценка:
# - correctness: бинарная проверка, содержит ли answer эталонный gold (для gap — проверка корректного отказа)
# - retrieval_hit@5: попал ли хотя бы один релевантный раздел в финальные top-5 документов (после фильтрации и рескора)
import json, re, csv
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

ROOT = Path.cwd()
DATA = ROOT / "data"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

# входные файлы
RAG_OUT = RES / "rag_generated_extractive.jsonl"
CHUNKS_FILE = DATA / "chunks_sentence.jsonl"
CORPUS_VEC = np.load(DATA / "corpus_vecs.npy")
META = json.loads((DATA / "corpus_meta.json").read_text(encoding="utf-8"))["items"]
KB = json.loads((DATA / "filmoskop_kb.json").read_text(encoding="utf-8"))
queries = KB["queries"]

# параметры для retrieval_hit: воспроизводим тот же pipeline (filtered + union dense+bm25 + dense rescoring)
DENSE_N = 50
BM25_N = 50
FINAL_K = 5

# load chunk texts + tokenization for BM25
chunk_texts = []
tokenized = []
with CHUNKS_FILE.open(encoding="utf-8") as f:
    for line in f:
        t = json.loads(line)["text"]
        chunk_texts.append(t)
        tokenized.append(re.findall(r"\w+", t.lower()))
bm25 = BM25Okapi(tokenized)

# index FAISS по всем векторам (мы ранее фильтровали арх. на уровне рескор; здесь используем те же вектора)
d = CORPUS_VEC.shape[1]
index = faiss.IndexFlatIP(d)
index.add(CORPUS_VEC)

# embedder для запросов
embedder = SentenceTransformer("intfloat/multilingual-e5-base", device="cpu")

# helper mapping chunk->doc
idx2doc = [int(m["doc_id"]) for m in META]

def chunk_idxs_to_unique_docs(idxs):
    seen=set(); docs=[]
    for ci in idxs:
        doc = idx2doc[int(ci)]
        if doc not in seen:
            docs.append(doc); seen.add(doc)
    return docs

# Загружаем ответы (раньше сгенерированные)
gen = []
with RAG_OUT.open(encoding="utf-8") as f:
    for line in f:
        gen.append(json.loads(line))

assert len(gen) == len(queries), "число ответов != числу запросов"

rows = []
for qi, q in enumerate(queries):
    qtext = q["query"]
    gold = (q.get("gold") or "").strip()
    kind = q.get("kind")
    answer = gen[qi].get("answer","").strip()
    # correctness:
    if kind == "gap":
        # ожидаем отказ: допускаем фразы с 'в базе знаний' или 'ответа не найден'
        a_low = answer.lower()
        correct = ("в базе знаний" in a_low) or ("ответа не найден" in a_low) or ("нет данных" in a_low)
    else:
        # простая подстрочная проверка эталона в ответе (case-insensitive)
        correct = (gold.lower() in answer.lower()) if gold else False

    # retrieval_hit: повторяем union(dense, bm25) + dense rescoring и берем уникальные doc ids топ5
    qv = embedder.encode("query: " + qtext, normalize_embeddings=True)
    qv = np.asarray(qv, dtype="float32").reshape(1,-1)
    D,I = index.search(qv, DENSE_N)
    dense_idxs = I[0].tolist()
    toks = re.findall(r"\w+", qtext.lower())
    bm = bm25.get_top_n(toks, range(len(chunk_texts)), n=BM25_N)
    # union and rescore by true cosine on full vectors
    cand = list(dict.fromkeys(dense_idxs + bm))
    if not cand:
        retrieved_docs = []
    else:
        cand_vecs = CORPUS_VEC[cand]
        sims = (cand_vecs @ qv.T).reshape(-1)
        order = sims.argsort()[::-1][:FINAL_K]
        top_chunk_idxs = [cand[i] for i in order]
        retrieved_docs = chunk_idxs_to_unique_docs(top_chunk_idxs)
    rel = set(q.get("relevant_docs", []))
    retrieval_hit = 1 if rel and (set(retrieved_docs[:FINAL_K]) & rel) else 0

    rows.append({
        "qid": qi, "kind": kind, "query": qtext,
        "answer": answer, "gold": gold,
        "correctness": int(bool(correct)),
        "retrieval_hit@5": retrieval_hit
    })

# агрегаты
def mean(xs): return sum(xs)/len(xs) if xs else 0.0
overall_correctness = mean([r["correctness"] for r in rows])
overall_retrieval_hit = mean([r["retrieval_hit@5"] for r in rows if (queries[r["qid"]].get("relevant_docs"))])

# breakdown by kind
by_kind = {}
for r in rows:
    k=r["kind"]
    by_kind.setdefault(k,[]).append(r)
print(f"Overall correctness: {overall_correctness:.3f}")
print(f"Overall retrieval_hit@5 (on queries with relevant_docs): {overall_retrieval_hit:.3f}")
for k, items in by_kind.items():
    corr = mean([i["correctness"] for i in items])
    rh = mean([i["retrieval_hit@5"] for i in items if queries[i["qid"]].get("relevant_docs")])
    print(f"{k}: n={len(items)} correctness={corr:.3f} retrieval_hit@5={rh:.3f}")

# сохраняем детальный CSV и JSONL
OUTCSV = RES / "final_evaluation.csv"
with OUTCSV.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    for r in rows:
        w.writerow(r)
OUTJSON = RES / "final_evaluation.jsonl"
with OUTJSON.open("w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("Saved CSV and JSONL to results/")
