# Итоговый отчёт — RAG для Фильмоскопа (Sprint 2)

Кратко
- Подход: filtered corpus (убрали архив/устаревшие разделы) → sentence chunks → эмбеддинги (multilingual-e5) → FAISS dense → union(dense+BM25) → dense rescoring → extractive генерация (темп=0) → LLM‑judging (semantic cosine).
- Целевые ориентиры: recall@5 ≥ 0.85, correctness ≥ 0.90. Результат по тесту (66 запросов):

Метрики (ключевые)
- retrieval_hit@5 (есть ответ в базе): 0.696
- filtered_rescore: precision@5 = 0.1679, recall@5 = 0.625, MRR = 0.5557
- semantic correctness (cosine >= 0.80): 0.833 (exact=1.00, semantic=0.84, multi=1.00, gap=0.30)

Что сделано
1) Аудит и очистка корпуса — удалены явно архивные/устаревшие разделы.  
2) Чанкинг — sentence‑based, chunk_size=800, overlap≈120.  
3) Эмбеддинги — multilingual‑e5, normalized, сохранены в data/corpus_vecs.npy.  
4) Retrieval baseline — IndexFlatIP; затем экспериментально: фильтрация + dense rescoring, hybrid и rerank тесты.  
5) Генерация — extractive из top‑chunks; отказ формируется, если max_sim < 0.65.  
6) Оценка — automatic: retrieval_hit, semantic correctness (cosine); подробные CSV в results/.

Рекомендации (3 конкретных шага)
1) В продакшн: оставить pipeline filtered + dense-rescore + extractive как основа; добавить простой reranker только если есть GPU и качественный multilang reranker (нап. bge-reranker) — сначала тестировать на top‑50.  
2) Улучшить gap detection: thresholding + доп. LLM‑prompt (HyDE) для semantic запросов, чтобы снизить false positives по gap.  
3) CI/Integrity: хранить модели и веса вне репо, добавить GitHub Actions, and store HF_TOKEN in GitHub Secrets.

Артефакты
- results/final_evaluation.jsonl, results/final_eval_semantic.csv, results/filtered_rescore_metrics.csv and others in results/.

