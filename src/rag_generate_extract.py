# src/rag_generate_extract.py
# Простой RAG: для каждого запроса берем кандидатов (filtered rescore),
# извлекаем предложения, содержащие токены запроса, собираем ответ.
# Если по порогу (макс cosine < THRESHOLD) релевантного контента нет — честный отказ.
import json, re
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

ROOT = Path.cwd()
DATA = ROOT / "data"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

CHUNKS_FILE = DATA / "chunks_sentence.jsonl"
META = json.loads((DATA / "corpus_meta.json").read_text(encoding="utf-8"))["items"]
CORPUS = np.load(DATA / "corpus_vecs.npy")
KB = json.loads((DATA / "filmoskop_kb.json").read_text(encoding="utf-8"))
queries = KB["queries"]

# параметры
DENSE_N = 50   # dense candidates
BM25_N = 50
FINAL_K = 5
THRESHOLD = 0.65  # порог similarity для уверенного ответа (можно скорректировать)

# подготовка BM25
chunk_texts = []
tokenized = []
with CHUNKS_FILE.open(encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        chunk_texts.append(obj["text"])
        tokenized.append(re.findall(r"\w+", obj["text"].lower()))
from rank_bm25 import BM25Okapi
bm25 = BM25Okapi(tokenized)

# FAISS
d = CORPUS.shape[1]
index = faiss.IndexFlatIP(d)
index.add(CORPUS)

# embedder
embedder = SentenceTransformer("intfloat/multilingual-e5-base", device="cpu")

# helper map chunk->doc
idx2doc = [int(m["doc_id"]) for m in META]

def unique_docs_from_chunk_idxs(idxs):
    seen=set(); docs=[]
    for ci in idxs:
        doc=idx2doc[int(ci)]
        if doc not in seen:
            docs.append(doc); seen.add(doc)
    return docs

def extractive_answer_from_chunks(query, top_chunk_idxs, max_len=400):
    """Извлекаем предложения из чанков, которые содержат токены из запроса."""
    qtokset = set(re.findall(r"\w+", query.lower()))
    sentences = []
    for ci in top_chunk_idxs:
        text = chunk_texts[int(ci)]
        for s in re.split(r'(?<=[\.\!\?…])\s+', text):
            tokens = set(re.findall(r"\w+", s.lower()))
            if tokens & qtokset:
                sentences.append(s.strip())
                if sum(len(x) for x in sentences) > max_len:
                    break
        if sum(len(x) for x in sentences) > max_len:
            break
    if not sentences:
        return ""
    # склеиваем и тримим
    out = " ".join(sentences)
    return out.strip()[:max_len]

results = []
for qi, q in enumerate(queries):
    qtext = q["query"]
    # dense top
    qv = embedder.encode("query: " + qtext, normalize_embeddings=True)
    qv = np.asarray(qv, dtype="float32").reshape(1,-1)
    D, I = index.search(qv, DENSE_N)
    dense_idxs = I[0].tolist()
    # bm25
    toks = re.findall(r"\w+", qtext.lower())
    bm = bm25.get_top_n(toks, range(len(chunk_texts)), n=BM25_N)
    # union
    cand = list(dict.fromkeys(dense_idxs + bm))
    if not cand:
        answer = ""
        max_sim = 0.0
    else:
        # точный пересчет similarity по полным векторам (быстро для небольшой candidate set)
        cand_vecs = CORPUS[cand]
        sims = (cand_vecs @ qv.T).reshape(-1)
        # выбрать топ FINAL_K по sims
        order = sims.argsort()[::-1][:FINAL_K]
        top_chunk_idxs = [cand[i] for i in order]
        max_sim = float(sims[order[0]]) if len(order)>0 else 0.0
        if max_sim < THRESHOLD:
            answer = ""  # будем считать, что нет уверенного контента
        else:
            answer = extractive_answer_from_chunks(qtext, top_chunk_idxs)
    if not answer:
        final_text = "В базе знаний ответа не найдено."
    else:
        final_text = answer
    results.append({"qid": qi, "query": qtext, "answer": final_text, "max_sim": max_sim})
# сохранить
OUTF = OUT / "rag_generated_extractive.jsonl"
with OUTF.open("w", encoding="utf-8") as f:
    for r in results:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("Saved", OUTF)
