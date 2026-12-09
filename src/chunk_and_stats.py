# src/chunk_and_stats.py
# Нарезка корпуса двумя стратегиями:
#  - fixed: фиксированные окна с перекрытием (chunk_size, overlap)
#  - sentence: сбор предложений в чанки (с overlap по предложениям)
# Сбор простых статистик по длинам чанков.
import json, re, statistics
from pathlib import Path
from tqdm import tqdm

DATA = Path("data")
OUT = Path("data")
RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

CLEAN = DATA / "filmoskop_kb_clean.json"
FIXED_OUT = OUT / "chunks_fixed.jsonl"
SENT_OUT = OUT / "chunks_sentence.jsonl"
REPORT = RESULTS / "chunk_report.csv"

chunk_size = 800
overlap = 120
overlap_step = chunk_size - overlap
overlap_sentences = 1

def load_docs():
    j = json.loads(CLEAN.read_text(encoding="utf-8"))
    return j.get("docs", [])

def fixed_chunks(text, doc_id):
    """Нарезка фиксированными окнами с заданным overlap (по символам)."""
    chunks = []
    if not text:
        return chunks
    step = max(1, overlap_step)
    i = 0
    cid = 0
    L = len(text)
    while i < L:
        chunk = text[i:i+chunk_size]
        chunks.append({"doc_id": doc_id, "chunk_id": cid, "text": chunk, "start": i, "end": min(i+chunk_size, L)})
        cid += 1
        if i+chunk_size >= L: break
        i += step
    return chunks

def sentence_chunks(text, doc_id):
    """Нарезка по предложениям: группируем предложения до заданного максимального размера."""
    sents = [s.strip() for s in re.split(r'(?<=[\.\!\?…])\s+', text) if s.strip()]
    chunks = []
    buf = []
    buf_len = 0
    cid = 0
    for sent in sents:
        if buf_len + len(sent) + (1 if buf else 0) <= chunk_size:
            buf.append(sent)
            buf_len += len(sent) + (1 if buf_len>0 else 0)
        else:
            chunks.append({"doc_id": doc_id, "chunk_id": cid, "text": " ".join(buf)})
            cid += 1
            keep = buf[-overlap_sentences:] if overlap_sentences and len(buf) >= overlap_sentences else []
            buf = keep + [sent]
            buf_len = sum(len(x)+1 for x in buf)
    if buf:
        chunks.append({"doc_id": doc_id, "chunk_id": cid, "text": " ".join(buf)})
    return chunks

def stats_from_chunks(chunks):
    lens = [len(c["text"]) for c in chunks]
    if not lens:
        return {"count":0}
    return {
        "count": len(lens),
        "mean": statistics.mean(lens),
        "median": statistics.median(lens),
        "min": min(lens),
        "max": max(lens),
        "pct_short_200": sum(1 for v in lens if v<200)/len(lens)
    }

def ends_with_punct(s):
    return bool(re.search(r'[\.\!\?…]\s*$', s.strip()))

docs = load_docs()
with FIXED_OUT.open("w", encoding="utf-8") as f_fixed, SENT_OUT.open("w", encoding="utf-8") as f_sent:
    fixed_all = []
    sent_all = []
    for d in tqdm(docs, desc="docs"):
        doc_id = d.get("doc_id")
        text = d.get("text","") or ""
        fc = fixed_chunks(text, doc_id)
        sc = sentence_chunks(text, doc_id)
        for c in fc:
            f_fixed.write(json.dumps(c, ensure_ascii=False) + "\n")
        for c in sc:
            f_sent.write(json.dumps(c, ensure_ascii=False) + "\n")
        fixed_all.extend(fc)
        sent_all.extend(sc)

fstats = stats_from_chunks(fixed_all)
sstats = stats_from_chunks(sent_all)

if fstats.get("count",0):
    mid = sum(1 for c in fixed_all if not ends_with_punct(c["text"]))
    fstats["pct_mid_sentence"] = mid / fstats["count"]
else:
    fstats["pct_mid_sentence"] = None

if sstats.get("count",0):
    sshort = sum(1 for c in sent_all if len(c["text"]) < chunk_size*0.5)
    sstats["pct_very_short"] = sshort / sstats["count"]
else:
    sstats["pct_very_short"] = None

with REPORT.open("w", encoding="utf-8") as r:
    r.write("method,count,mean,median,min,max,pct_short_200,pct_mid_sentence_or_very_short\n")
    r.write(f"fixed,{fstats.get('count',0)},{fstats.get('mean','')},{fstats.get('median','')},{fstats.get('min','')},{fstats.get('max','')},{fstats.get('pct_short_200','')},{fstats.get('pct_mid_sentence','')}\n")
    r.write(f"sentence,{sstats.get('count',0)},{sstats.get('mean','')},{sstats.get('median','')},{sstats.get('min','')},{sstats.get('max','')},{sstats.get('pct_short_200','')},{sstats.get('pct_very_short','')}\n")

print("Fixed chunks written to", FIXED_OUT, "| count:", fstats.get("count",0))
print("Sentence chunks written to", SENT_OUT, "| count:", sstats.get("count",0))
print("Fixed stats:", fstats)
print("Sentence stats:", sstats)
print("Report saved to", REPORT)
