"""Load a document folder and chunk it.

Supported: .pdf (pypdf), .md/.txt, .csv (pandas; rows are rendered as
"col: value | ..." lines so both BM25 and embeddings can match them).
Chunk ids are stable for a given (chunk_size, overlap): "<file name>#<n>".
"""
from __future__ import annotations

import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT_EXT = {".md", ".txt", ".markdown"}
SUPPORTED = TEXT_EXT | {".pdf", ".csv"}


@dataclass
class Document:
    name: str            # file name, used as the citation key
    kind: str            # pdf | text | csv
    text: str            # full text (csv: rendered rows)
    page_starts: list[int] = field(default_factory=list)  # pdf: char offset where each page starts
    csv_header: list[str] = field(default_factory=list)
    csv_rows: list[str] = field(default_factory=list)


@dataclass
class Chunk:
    id: str
    doc: str
    text: str
    page: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def resolve_dir(data_dir: str | Path) -> Path:
    p = Path(data_dir)
    if not p.is_absolute():
        p = ROOT / p
    # accept either data/<name> or data/<name>/docs
    if (p / "docs").is_dir():
        p = p / "docs"
    if not p.is_dir():
        raise FileNotFoundError(f"document folder not found: {p}")
    return p


# ------------------------------------------------------------------ loading
_SOFT_WRAP = re.compile(r"(?<![.:;!?\n])\n(?=[a-z0-9(\"'])")


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    text = _SOFT_WRAP.sub(" ", text)  # re-join lines that pypdf wrapped mid-sentence
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _load_pdf(path: Path) -> Document:
    from pypdf import PdfReader

    parts, starts, pos = [], [], 0
    for page in PdfReader(str(path)).pages:
        t = _clean(page.extract_text() or "")
        starts.append(pos)
        parts.append(t)
        pos += len(t) + 2
    return Document(path.name, "pdf", "\n\n".join(parts), page_starts=starts)


def _load_csv(path: Path) -> Document:
    import pandas as pd

    df = pd.read_csv(path, dtype=str).fillna("")
    header = [str(c) for c in df.columns]
    rows = [" | ".join(f"{c}: {r[c]}" for c in header) for _, r in df.iterrows()]
    return Document(path.name, "csv", "\n".join(rows), csv_header=header, csv_rows=rows)


def load_folder(data_dir: str | Path) -> list[Document]:
    folder = resolve_dir(data_dir)
    docs: list[Document] = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED or path.name.startswith("."):
            continue
        ext = path.suffix.lower()
        try:
            if ext == ".pdf":
                doc = _load_pdf(path)
            elif ext == ".csv":
                doc = _load_csv(path)
            else:
                doc = Document(path.name, "text", _clean(path.read_text(encoding="utf-8", errors="ignore")))
        except Exception as e:  # one bad file must not kill an unattended run
            print(f"[ingest] skipped {path.name}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        if doc.text.strip():
            docs.append(doc)
        else:
            print(f"[ingest] skipped {path.name}: no extractable text", file=sys.stderr)
    if not docs:
        raise ValueError(f"no readable documents in {folder}")
    return docs


# ------------------------------------------------------------------ chunking
def _cut_point(text: str, start: int, end: int, min_len: int) -> int:
    """Best boundary in text[start+min_len:end]: paragraph > line > sentence > space."""
    window = text[start + min_len : end]
    for sep in ("\n\n", "\n", ". ", "; ", " "):
        i = window.rfind(sep)
        if i != -1:
            return start + min_len + i + len(sep)
    return end


def _chunk_text(doc: Document, size: int, overlap: int) -> list[Chunk]:
    text, chunks, start, n = doc.text, [], 0, 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            end = _cut_point(text, start, end, int(size * 0.6))
        piece = text[start:end].strip()
        if piece:
            page = None
            if doc.page_starts:
                page = max(i for i, s in enumerate(doc.page_starts) if s <= start) + 1
            chunks.append(Chunk(f"{doc.name}#{n}", doc.name, piece, page))
            n += 1
        if end >= len(text):
            break
        nxt = max(end - overlap, start + 1)
        sp = text.find(" ", nxt)  # don't start mid-word
        start = sp + 1 if overlap and sp != -1 and sp < end else nxt
    return chunks


def _chunk_csv(doc: Document, size: int) -> list[Chunk]:
    """Pack whole rows into chunks (never split a row); no overlap needed."""
    chunks, buf, n = [], [], 0
    for row in doc.csv_rows:
        if buf and sum(len(r) + 1 for r in buf) + len(row) > size:
            chunks.append(Chunk(f"{doc.name}#{n}", doc.name, "\n".join(buf)))
            buf, n = [], n + 1
        buf.append(row)
    if buf:
        chunks.append(Chunk(f"{doc.name}#{n}", doc.name, "\n".join(buf)))
    return chunks


def chunk_documents(docs: list[Document], chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    overlap = min(overlap, chunk_size // 2)
    out: list[Chunk] = []
    for d in docs:
        out.extend(_chunk_csv(d, chunk_size) if d.kind == "csv" else _chunk_text(d, chunk_size, overlap))
    return out


# ------------------------------------------------------------------ folder summary (for intake)
def folder_summary(data_dir: str | Path, preview_chars: int = 500) -> str:
    """Compact description of a folder for prompts: names, sizes, previews, CSV headers."""
    lines = []
    for d in load_folder(data_dir):
        if d.kind == "csv":
            lines.append(f"### {d.name} (CSV, {len(d.csv_rows)} rows)\nColumns: {', '.join(d.csv_header)}\n"
                         f"Sample rows:\n" + "\n".join(d.csv_rows[:3]))
        else:
            pages = f", {len(d.page_starts)} pages" if d.page_starts else ""
            lines.append(f"### {d.name} ({d.kind.upper()}{pages}, {len(d.text.split())} words)\n"
                         f"{d.text[:preview_chars].strip()}...")
    return "\n\n".join(lines)


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "data/hr_policy"
    size = int(sys.argv[2]) if len(sys.argv) > 2 else 800
    docs = load_folder(folder)
    chunks = chunk_documents(docs, size, 120)
    for d in docs:
        n = sum(c.doc == d.name for c in chunks)
        print(f"{d.name:<36} {d.kind:<5} {len(d.text):>6} chars  {n:>3} chunks")
    print(f"TOTAL: {len(docs)} docs, {len(chunks)} chunks (chunk_size={size})")
    print("\nSample chunk:", chunks[1].id, f"(page {chunks[1].page})" if chunks[1].page else "")
    print(chunks[1].text[:400])
    print("\ningest OK")
