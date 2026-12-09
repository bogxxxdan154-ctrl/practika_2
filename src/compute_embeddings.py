# src/compute_embeddings.py
# Вычисление эмбеддингов для чанков (sentence-based) и сохранение матрицы и метаданных.
import json
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

CHUNKS_FILE = Path("data/chunks_sentence.jsonl")
OUT_VEC = Path("data/corpus_vecs.npy")
OUT_META = Path("data/corpus_meta.json")

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device for embeddings:", device)

model = SentenceTransformer("intfloat/multilingual-e5-base", device=device)

texts = []
meta = []
with CHUNKS_FILE.open("r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        obj = json.loads(line)
        texts.append(obj.get("text",""))
        meta.append({"doc_id": obj.get("doc_id"), "chunk_id": obj.get("chunk_id"), "idx": i})

batch_size = 64 if device == "cuda" else 16
print(f"Encoding {len(texts)} chunks with batch_size={batch_size} ...")
embs = model.encode([ "passage: " + t for t in texts ],
                    batch_size=batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=True)

arr = np.ascontiguousarray(embs, dtype="float32")
np.save(OUT_VEC, arr)
OUT_META.write_text(json.dumps({"items": meta}, ensure_ascii=False, indent=2), encoding="utf-8")
print("Saved", OUT_VEC, "shape:", arr.shape)
print("Saved metadata to", OUT_META)
