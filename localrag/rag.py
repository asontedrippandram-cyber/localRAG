from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


DEFAULT_INDEX_PATH = ".localrag/index.json"
SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".py", ".js", ".ts", ".tsx", ".jsx", ".json", ".yaml", ".yml"}
TOKEN_RE = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)


@dataclass
class Chunk:
    id: str
    path: str
    title: str
    text: str
    tokens: list[str]


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 120) -> list[str]:
    normalized = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        if end < len(normalized):
            boundary = max(normalized.rfind("\n\n", start, end), normalized.rfind(". ", start, end))
            if boundary > start + chunk_size // 2:
                end = boundary + 1
        chunks.append(normalized[start:end].strip())
        if end >= len(normalized):
            break
        start = max(0, end - overlap)
    return [chunk for chunk in chunks if chunk]


def iter_files(paths: Iterable[str], root: Path) -> Iterable[Path]:
    for raw_path in paths:
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = root / path
        path = path.resolve()
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield path
        elif path.is_dir():
            for child in path.rglob("*"):
                if child.is_file() and child.suffix.lower() in SUPPORTED_SUFFIXES and ".localrag" not in child.parts:
                    yield child


class LocalRAG:
    def __init__(self, root: str | os.PathLike[str] | None = None, index_path: str | os.PathLike[str] | None = None):
        self.root = Path(root or os.getcwd()).resolve()
        configured_index = index_path or os.environ.get("LOCALRAG_INDEX") or DEFAULT_INDEX_PATH
        self.index_path = Path(configured_index)
        if not self.index_path.is_absolute():
            self.index_path = self.root / self.index_path

    def ingest(self, paths: list[str], chunk_size: int = 900, overlap: int = 120) -> dict:
        chunks: list[Chunk] = []
        files = sorted(set(iter_files(paths, self.root)))
        for file_path in files:
            try:
                text = file_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                text = file_path.read_text(encoding="utf-8", errors="ignore")
            rel_path = str(file_path.relative_to(self.root)) if file_path.is_relative_to(self.root) else str(file_path)
            title = self._title_for(rel_path, text)
            for index, chunk in enumerate(chunk_text(text, chunk_size=chunk_size, overlap=overlap)):
                chunk_id = f"{rel_path}#{index + 1}"
                chunks.append(Chunk(id=chunk_id, path=rel_path, title=title, text=chunk, tokens=tokenize(chunk)))

        payload = {
            "version": 1,
            "root": str(self.root),
            "chunk_count": len(chunks),
            "file_count": len(files),
            "chunks": [chunk.__dict__ for chunk in chunks],
        }
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"indexed_files": len(files), "indexed_chunks": len(chunks), "index_path": str(self.index_path)}

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        index = self._load_index()
        chunks = [Chunk(**chunk) for chunk in index.get("chunks", [])]
        query_tokens = tokenize(query)
        if not query_tokens or not chunks:
            return []

        doc_freq = Counter()
        chunk_term_counts = []
        for chunk in chunks:
            counts = Counter(chunk.tokens)
            chunk_term_counts.append(counts)
            doc_freq.update(counts.keys())

        avg_len = sum(len(chunk.tokens) for chunk in chunks) / max(1, len(chunks))
        scored = []
        for chunk, counts in zip(chunks, chunk_term_counts):
            score = self._bm25(query_tokens, counts, doc_freq, len(chunks), len(chunk.tokens), avg_len)
            if query.lower() in chunk.text.lower():
                score += 1.5
            if score > 0:
                scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "id": chunk.id,
                "path": chunk.path,
                "title": chunk.title,
                "score": round(score, 4),
                "snippet": self._snippet(chunk.text, query_tokens),
            }
            for score, chunk in scored[: max(1, top_k)]
        ]

    def answer(self, question: str, top_k: int = 5) -> dict:
        results = self.search(question, top_k=top_k)
        context = "\n\n".join(f"[{idx}] {item['path']} ({item['id']})\n{item['snippet']}" for idx, item in enumerate(results, 1))
        answer = (
            "I found the following local context. Use it to answer the question in your model response:\n\n"
            f"{context}"
            if context
            else "No matching local context was found. Ingest documents first or broaden the query."
        )
        return {"question": question, "answer": answer, "sources": results}

    def stats(self) -> dict:
        index = self._load_index(required=False)
        return {
            "root": str(self.root),
            "index_path": str(self.index_path),
            "indexed_files": index.get("file_count", 0),
            "indexed_chunks": index.get("chunk_count", 0),
        }

    def _load_index(self, required: bool = True) -> dict:
        if not self.index_path.exists():
            if required:
                raise FileNotFoundError(f"Index does not exist: {self.index_path}. Run localrag ingest <path> first.")
            return {}
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    @staticmethod
    def _bm25(query_tokens: list[str], counts: Counter, doc_freq: Counter, doc_count: int, doc_len: int, avg_len: float) -> float:
        k1 = 1.5
        b = 0.75
        score = 0.0
        for token in query_tokens:
            freq = counts.get(token, 0)
            if freq == 0:
                continue
            idf = math.log(1 + (doc_count - doc_freq[token] + 0.5) / (doc_freq[token] + 0.5))
            denom = freq + k1 * (1 - b + b * doc_len / max(1.0, avg_len))
            score += idf * (freq * (k1 + 1)) / denom
        return score

    @staticmethod
    def _title_for(path: str, text: str) -> str:
        for line in text.splitlines()[:20]:
            stripped = line.strip()
            if stripped.startswith("#"):
                return stripped.lstrip("#").strip() or path
        return Path(path).name

    @staticmethod
    def _snippet(text: str, query_tokens: list[str], width: int = 700) -> str:
        lower = text.lower()
        positions = [lower.find(token) for token in query_tokens if lower.find(token) >= 0]
        if not positions:
            return text[:width].strip()
        center = min(positions)
        start = max(0, center - width // 4)
        end = min(len(text), start + width)
        return text[start:end].strip()
