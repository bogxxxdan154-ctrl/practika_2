# src/inspect_failures.py
# Вывод худших запросов по recall@5 и печать топ-10 найденных чанков (snippet)
import json
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import torch

ROOT = Path.cwd()
DATA = ROOT / "data"

CORPUS_VEC = DATA / "corpus_vecs.npy"
META = json.loads((DATA / "corpus_meta.json").read_text(encoding="utf-8"))
KB = json.loads((DATA / "filmoskop_kb.json").read_text(encoding="utf-8"))
CHUNKS_FILE = DATA / "chunks_sentence.jsonl"

# load chunk texts
chunk_texts = []
with CHUNKS_FILE.open("r", encoding="utf-8") as f:
    for line in f:
        chunk_texts.append(json.loads(line)["text"])

# build index
corpus = np.load(CORPUS_VEC)
d = corpus.shape[1]
index = faiss.IndexFlatIP(d)
index.add(corpus)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer("intfloat/multilingual-e5-base", device=device)

def retrieve_topk(query, k=20):
    qv = model.encode("query: " + query, normalize_embeddings=True)
    qv = np.asarray(qv, dtype="float32").reshape(1, -1)
    D, I = index.search(qv, k)
    return I[0].tolist(), D[0].tolist()

idx2meta = META["items"]

def chunk_idxs_to_unique_docs(idxs):
    seen = set(); docs = []
    for ci in idxs:
        doc = int(idx2meta[ci]["doc_id"])
        if doc not in seen:
            docs.append(doc); seen.add(doc)
    return docs

queries = KB.get("queries", [])
bad = []
for qi, q in enumerate(queries):
    rel = set(q.get("relevant_docs", []))
    if not rel:
        continue
    ids, _ = retrieve_topk(q["query"], k=5)
    docs = chunk_idxs_to_unique_docs(ids)
    recall5 = len(set(docs[:5]) & rel) / len(rel)
    if recall5 < 0.5:
        bad.append((qi, q, docs, recall5))
bad.sort(key=lambda x: x[3])
print(f"Found {len(bad)} queries with recall@5 < 0.5\n")
for qi, q, docs, r in bad[:10]:
    print("----")
    print(f"qid={qi} kind={q['kind']} recall@5={r:.3f}")
    print("query:", q["query"])
    print("relevant_docs:", q.get("relevant_docs"))
    print("\nTop retrieved (chunk idx -> doc_id) and snippets:")
    ids, scores = retrieve_topk(q["query"], k=10)
    for ci, sc in zip(ids, scores):
        meta = idx2meta[ci]
        docid = int(meta["doc_id"])
        text = chunk_texts[ci][:200].replace("\n"," ")
        print(f"  chunk_idx={ci} doc={docid} score={sc:.4f}")
        print(f"    {text}")
    print("\nContext titles for relevant docs (if any):")
    for docid in q.get("relevant_docs", []):
        try:
            title = next(d["title"] for d in KB["docs"] if d["doc_id"]==docid)
        except StopIteration:
            title = "<not found>"
        print(f"  {docid}: {title}")
    print("\n")
