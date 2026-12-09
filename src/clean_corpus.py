# src/clean_corpus.py
# Скрипт очистки корпуса: парсинг HTML, нормализация текста,
# отбраковка явного мусора и дедупликация по хэшу.
import json
import unicodedata
import html
import hashlib
import re
from bs4 import BeautifulSoup
from pathlib import Path
from tqdm import tqdm

ROOT = Path.cwd()
DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "filmoskop_kb.json"
OUT_JSON = DATA_DIR / "filmoskop_kb_clean.json"
OUT_TXT = DATA_DIR / "filmoskop_corpus.txt"

def html_to_text(s: str) -> str:
    """Если есть HTML-теги — парсим и возвращаем текст, иначе возвращаем вход."""
    if "<" in s and ">" in s:
        soup = BeautifulSoup(s, "lxml")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        return soup.get_text(separator="\n")
    return s

def normalize_text(s: str) -> str:
    """Нормализация Unicode, разворачивание HTML сущностей, удаление непечатаемых символов,
    исправление переносов с дефисом, схлопывание одиночных переносов в пробелы,
    удаление лишних пробелов и обрезка."""
    s = unicodedata.normalize("NFC", s)
    s = html.unescape(s)
    s = "".join(ch for ch in s if (ch == "\n" or ch.isprintable()))
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    # склейка слов, разорванных на переносе: "конструк-\nция" -> "конструкция"
    s = re.sub(r"(\w)-\n(\w)", r"\1\2", s)
    # одиночный перевод строки внутри параграфа -> пробел
    s = re.sub(r"(?<!\n)\n(?!\n)", " ", s)
    # более трёх переводов строки -> два (разделение абзацев)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()

def non_print_ratio(s: str) -> float:
    """Доля непечатаемых символов в строке."""
    if not isinstance(s, str):
        return 1.0
    total = len(s)
    if total == 0:
        return 1.0
    non_print = sum(1 for ch in s if (ch == "\n" or ch.isprintable()) == False)
    return non_print / total

def is_trash(s: str) -> bool:
    """Простые эвристики для мусора: очень короткие тексты, много непечатаемых символов
    или строка, состоящая только из цифр/символов."""
    if not s or len(s.strip()) < 20:
        return True
    if non_print_ratio(s) > 0.5:
        return True
    if re.fullmatch(r"[\d\W]+", s.strip()):
        return True
    return False

def main():
    if not RAW_PATH.exists():
        raise SystemExit(f"input not found: {RAW_PATH}")
    data = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    docs = data.get("docs", [])
    out = []
    seen = set()
    # проход по разделам: парсим, нормализуем, фильтруем и дедуплим
    for d in tqdm(docs, desc="docs"):
        raw = d.get("raw", "") or ""
        t = html_to_text(raw)
        t = normalize_text(t)
        if is_trash(t):
            continue
        h = hashlib.sha256(t.encode("utf-8")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        out.append({
            "doc_id": d.get("doc_id"),
            "title": d.get("title"),
            "category": d.get("category"),
            "text": t
        })
    OUT_JSON.write_text(json.dumps({"docs": out}, ensure_ascii=False, indent=2), encoding="utf-8")
    with OUT_TXT.open("w", encoding="utf-8") as f:
        for d in out:
            # один документ в строку, удобно для BM25 и подсчёта эмбеддингов
            f.write(d["text"].replace("\n", " ") + "\n")
    print("Done. Kept:", len(out))

if __name__ == "__main__":
    main()
