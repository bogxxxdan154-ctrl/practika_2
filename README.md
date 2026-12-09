RAG проект: Фильмоскоп — итоговый пакет (вариант A)
===================================================

Кратко — что сделано
--------------------
- Подготовка корпуса: выкачан raw JSON, выполнена очистка (HTML→text, normalize, удаление мусора, дедупликация).  
- Чанкинг: sentence‑based (chunk_size=800, overlap≈120).  
- Эмбеддинги: multilingual‑e5 (нормализованные вектора), сохранены в data/corpus_vecs.npy.  
- Retrieval: FAISS IndexFlatIP baseline.  
- Улучшение retrieval: фильтрация устаревших/архивных разделов + dense rescoring на union(dense+BM25).  
- Генерация: простая extractive‑генерация ответов из top‑chunks; при слабом сигнале возвращается честный отказ.  
- Оценка: автоматическая — retrieval_hit@5 и semantic correctness (cosine(answer_emb, gold_emb) ≥ 0.80).

Ключевые результаты (по test set 66 запросов)
---------------------------------------------
- retrieval_hit@5: 0.696 (доля запросов, для которых релевантный раздел дошёл в топ‑5).  
- filtered_rescore: precision@5 ≈ 0.168, recall@5 = 0.625, MRR ≈ 0.556.  
- semantic correctness (cosine ≥ 0.80): 0.833 overall  
  - exact = 1.00, semantic = 0.84, multi = 1.00, gap = 0.30

Артефакты (что приложено)
-------------------------
- notebooks/filmoskop_rag.ipynb — основной notebook (выполненные ячейки).  
- src/*.py — скрипты этапов: очистка, чанкинг, эмбеддинги, FAISS eval, фильтрация, рескор, rag generation, оценка.  
- data/ — входной raw JSON и очищённый JSON; чанки в jsonl; (вектора .npy не включены в репо если большие).  
- results/ — CSV/JSONL с метриками и FINAL_REPORT.md.  
- .gitignore исключает venv, большие .npy и веса.

Минимальные требования
----------------------
- Python 3.10+  
- Установленные пакеты (см. requirements.txt): numpy, pandas, bs4, rank_bm25, sentence-transformers, faiss-cpu, scikit-learn, tqdm, jupyterlab (для ноутбука).

Как воспроизвести (быстро и детерминированно)
---------------------------------------------
1) Клонировать репо
git clone git@github.com:bogxxxdan154-ctrl/practika_2.git
cd practika_2


2) Подготовить окружение
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

3) Запустить pipeline по шагам (рекомендуемый порядок)
python src/clean_corpus.py
python src/chunk_and_stats.py
python src/compute_embeddings.py
python src/rescore_filtered_dense.py
python src/rag_generate_extract.py
python src/evaluate_semantic_correctness.py

Либо открыть `notebooks/filmoskop_rag.ipynb` и выполнить Run All (kernel: Python из venv).

4) Посмотреть ключевые результаты
ls -lh results/
head -n 3 results/final_evaluation.jsonl
head -n 10 results/final_eval_semantic.csv


Воспроизводимость и настройки
-----------------------------
- Kernel: используйте Python из venv. Зарегистрируйте ipykernel при необходимости:
source venv/bin/activate
python -m ipykernel install --user --name=filmoskop --display-name "Python (filmoskop venv)"

- Seed фиксирован: SEED = 42 в ноутбуке и скриптах.  
- Для генерации/LLM в будущем использовать temperature=0 для воспроизводимости.

Ограничения и замечания
-----------------------
- Pipeline минимален и детерминирован: extractive генерация и semantic judge дают стабильную оценку; gap‑запросы требуют дальнейшей доработки (HyDE / query expansion / ручная разметка).  
- Веса моделей и большие бинарники (.npy, .safetensors) не включены в репо; при необходимости загрузите их отдельно по инструкции в notebook.
