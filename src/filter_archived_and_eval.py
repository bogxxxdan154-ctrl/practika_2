# src/filter_archived_and_eval.py
# Эксперимент: убрать из индекса разделы, помеченные как "архив" / "устарел" и пересчитать recall@5
import json, re
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import torch

ROOT = Path.cwd()
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

CHUNKS = DATA / "chunks_sentence.jsonl"
META = json.loads((DATA / "corpus_meta.json").read_text(encoding="utf-8"))
VEC = DATA / "corpus_vecs.npy"
KB = json.loads((DATA / "filmoskop_kb.json").read_text(encoding="utf-8"))

ARCHIVE_PATTERNS = [
    r"\bархив\b", r"\bустарел", r"страница не найдена", r"статья обновля", r"\bархивн", r"\bархив\W"
]
arch_re = re.compile("|".join(ARCHIVE_PATTERNS), flags=re.I)

meta = META["items"]
kb = KB
docs_by_id = {d["doc_id"]: d for d in kb.get("docs", [])}

archived_docs = set()
for m in meta:
    doc_id = int(m["doc_id"])
    doc = docs_by_id.get(doc_id, {})
    title = (doc.get("title") or "")
    raw = (doc.get("text") or doc.get("raw") or "")
    combined = (title + " " + raw)[:2000]
    if arch_re.search(combined):
        archived_docs.add(doc_id)

print("Archived doc ids count:", len(archived_docs))

vecs = np.load(VEC)
keep_idxs = []
with CHUNKS.open("r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        obj = json.loads(line)
        doc_id = int(obj["doc_id"])
        if doc_id in archived_docs:
            continue
        keep_idxs.append(i)

print("Chunks total:", vecs.shape[0], "Keep after filter:", len(keep_idxs))
if not keep_idxs:
    print("No chunks left after filtering. Aborting.")
    raise SystemExit(1)

filtered = vecs[keep_idxs]
d = filtered.shape[1]
index = faiss.IndexFlatIP(d)
index.add(filtered)
print("Built filtered FAISS index with", index.ntotal, "vectors")

device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer("intfloat/multilingual-e5-base", device=device)
queries = kb.get("queries", [])
q_texts = ["query: " + q["query"] for q in queries]
q_embs = model.encode(q_texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
q_embs = np.ascontiguousarray(q_embs.astype("float32"))

TOP_K = 20
D, I = index.search(q_embs, TOP_K)

filtered_pos_to_chunk = {pos: keep_idxs[pos] for pos in range(len(keep_idxs))}
orig_meta = meta

def chunk_idxs_to_unique_docs(filtered_idxs):
    seen=set(); docs=[]
    for fi in filtered_idxs:
        orig_ci = filtered_pos_to_chunk[int(fi)]
        docid = int(orig_meta[orig_ci]["doc_id"])
        if docid not in seen:
            docs.append(docid); seen.add(docid)
    return docs

recalls=[]
for qi,q in enumerate(queries):
    rel=set(q.get("relevant_docs", []))
    if not rel:
        continue
    retrieved_docs = chunk_idxs_to_unique_docs(I[qi,:5].tolist())
    r = len(set(retrieved_docs[:5]) & rel) / len(rel)
    recalls.append(r)

mean_recall5 = sum(recalls)/len(recalls) if recalls else 0.0
print("Filtered mean recall@5 (only queries with rel docs):", mean_recall5)
out = RESULTS / "filtered_recall_summary.txt"
out.write_text(f"archived_docs={len(archived_docs)}\nchunks_before={vecs.shape[0]}\nchunks_after={len(keep_idxs)}\nmean_recall5={mean_recall5}\n", encoding="utf-8")
print("Saved summary to", out)
