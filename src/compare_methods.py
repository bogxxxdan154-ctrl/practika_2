# src/compare_methods.py
# Сравниваем recall@5 по qid для трёх результатов: baseline, hybrid, rerank
# Ожидает CSV файлы: results/baseline_metrics.csv, results/hybrid_metrics.csv, results/rerank_metrics.csv
import csv
from pathlib import Path
from collections import defaultdict

ROOT = Path.cwd()
RES = ROOT / "results"

BASE = RES / "baseline_metrics.csv"
HYBRID = RES / "hybrid_metrics.csv"
RERANK = RES / "rerank_metrics.csv"
OUT = RES / "compare_summary.csv"

def read_csv(path):
    rows = {}
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            qid = int(row.get("qid") or row.get("qid") )
            rows[qid] = row
    return rows

base = read_csv(BASE)
hybrid = read_csv(HYBRID)
rerank = read_csv(RERANK)

all_qids = sorted(set(base.keys()) | set(hybrid.keys()) | set(rerank.keys()))

# Составим таблицу recall@5 для каждого метода и дельты
summary = []
for q in all_qids:
    b = base.get(q, {})
    h = hybrid.get(q, {})
    r = rerank.get(q, {})
    def get_recall(d):
        v = d.get("recall@5", "")
        try:
            return float(v) if v != "" else None
        except:
            return None
    rb = get_recall(b)
    rh = get_recall(h)
    rr = get_recall(r)
    # delta rerank - baseline (None как 0 для сравнения приводим, но пометим)
    delta_rerank = None
    if rb is not None and rr is not None:
        delta_rerank = rr - rb
    elif rb is None and rr is not None:
        delta_rerank = rr
    elif rb is not None and rr is None:
        delta_rerank = -rb
    summary.append({
        "qid": q,
        "kind": (b.get("kind") or h.get("kind") or r.get("kind") or ""),
        "recall_baseline": rb if rb is not None else "",
        "recall_hybrid": rh if rh is not None else "",
        "recall_rerank": rr if rr is not None else "",
        "delta_rerank_minus_base": delta_rerank if delta_rerank is not None else ""
    })

# сортировка по убыванию ухудшения и улучшения
worsened = sorted([s for s in summary if isinstance(s["delta_rerank_minus_base"], (int,float))], key=lambda x: x["delta_rerank_minus_base"])[:15]
improved = sorted([s for s in summary if isinstance(s["delta_rerank_minus_base"], (int,float))], key=lambda x: -x["delta_rerank_minus_base"])[:15]

# вывести кратко
print("ТОП 15 улучшений (delta rerank - baseline):")
for s in improved:
    print(f"qid={s['qid']} kind={s['kind']} delta={s['delta_rerank_minus_base']:.3f} base={s['recall_baseline']} rerank={s['recall_rerank']} hybrid={s['recall_hybrid']}")

print("\nТОП 15 ухудшений (самые большие отрицательные delta):")
for s in worsened:
    print(f"qid={s['qid']} kind={s['kind']} delta={s['delta_rerank_minus_base']:.3f} base={s['recall_baseline']} rerank={s['recall_rerank']} hybrid={s['recall_hybrid']}")

# сохранить CSV сравнения
import csv
with OUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
    writer.writeheader()
    for s in summary:
        writer.writerow(s)

print("\nSaved to", OUT)
