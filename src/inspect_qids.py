# src/inspect_qids.py
# Запуск: python src/inspect_qids.py 1 6 7
import sys, json, re
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

ROOT=Path.cwd(); DATA=ROOT/"data"; RES=ROOT/"results"
CHUNKS=DATA/"chunks_sentence.jsonl"
META=json.loads((DATA/"corpus_meta.json").read_text(encoding="utf-8"))["items"]
CORPUS=np.load(DATA/"corpus_vecs.npy")
KB=json.loads((DATA/"filmoskop_kb.json").read_text(encoding="utf-8"))
queries=KB["queries"]
chunk_texts=[json.loads(l)["text"] for l in CHUNKS.open(encoding="utf-8")]

# build index
d=CORPUS.shape[1]; index=faiss.IndexFlatIP(d); index.add(CORPUS)
embedder=SentenceTransformer("intfloat/multilingual-e5-base", device="cpu")

def idxs_to_docs(idxs):
    seen=set(); docs=[]
    for ci in idxs:
        doc=int(META[int(ci)]["doc_id"])
        if doc not in seen:
            docs.append(doc); seen.add(doc)
    return docs

def show_for_q(qid):
    q=queries[int(qid)]
    print("====")
    print("qid", qid, "kind", q["kind"])
    print("query:", q["query"])
    print("relevant_docs:", q.get("relevant_docs"))
    # baseline dense top20
    qv=embedder.encode("query: "+q["query"], normalize_embeddings=True)
    qv=np.asarray(qv,dtype="float32").reshape(1,-1)
    D,I=index.search(qv,20)
    print("\nDense top20 (chunk_idx -> doc):")
    for ci,sc in zip(I[0], D[0]):
        print(ci, "->", META[int(ci)]["doc_id"], f"score={sc:.3f}", "|", chunk_texts[int(ci)][:140].replace("\n"," "))
    # hybrid from results files
    import csv
    def read_method_csv(name):
        p=Path(f"results/{name}_metrics.csv")
        if not p.exists(): return None
        rows={}
        with p.open(encoding="utf-8") as f:
            r=csv.DictReader(f)
            for row in r: rows[int(row["qid"])]=row
        return rows.get(int(qid))
    for m in ("baseline","hybrid","rerank"):
        row=read_method_csv(m)
        print(f"\nFrom {m} csv for this qid:", row)
    print("\n")

if __name__=="__main__":
    if len(sys.argv)<=1:
        print("usage: python src/inspect_qids.py <qid> ...")
        sys.exit(1)
    for q in sys.argv[1:]:
        show_for_q(q)
