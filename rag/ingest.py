"""PDF -> page-aware chunks -> embeddings. One chunk never spans two pages, so every chunk has an exact (file, page) citation."""
import argparse
import json
import re
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

from . import config, ollama_client


def extract_pages(pdf_path):
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            yield i, re.sub(r"\s+", " ", page.get_text("text")).strip()


def chunk_words(text, size, overlap):
    words = text.split()
    step = max(size - overlap, 1)
    for start in range(0, len(words), step):
        yield " ".join(words[start:start + size])
        if start + size >= len(words):
            break


def doc_title(pdf_path):
    """'Employment Agreement_LR_pg2' -> 'Employment Agreement' (page suffix dropped)."""
    return re.sub(r"_LR_pg\d+$|_pg\d+$", "", Path(pdf_path).stem).replace("_", " ").strip()


def build_index(corpus_dir, out_dir, size=config.CHUNK_WORDS, overlap=config.CHUNK_OVERLAP, context=False):
    chunks, empty_pages = [], []
    for pdf in sorted(Path(corpus_dir).glob("*.pdf")):
        for page, text in extract_pages(pdf):
            if not text:
                empty_pages.append((pdf.name, page))
                continue
            for n, piece in enumerate(chunk_words(text, size, overlap)):
                if context:  # contextual augmentation: the title goes into the indexed text
                    piece = f"[{doc_title(pdf)}] {piece}"
                chunks.append({"chunk_id": f"{pdf.stem}-p{page}-c{n}", "source": pdf.name, "page": page, "text": piece})
    if not chunks:
        raise SystemExit(f"No text extracted from {corpus_dir}. Add PDFs (scanned PDFs need OCR / a VLM).")

    embs = np.array(ollama_client.embed([c["text"] for c in chunks], task="document"), dtype=np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "chunks.jsonl").write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n", encoding="utf-8")
    np.save(out_dir / "embeddings.npy", embs)
    (out_dir / "meta.json").write_text(json.dumps({
        "chunk_words": size, "overlap": overlap,
        "embed_provider": getattr(config, "EMBED_PROVIDER", "ollama"),
        "embed_model": config.EMBED_MODEL, "embed_dim": int(embs.shape[1]),
        "n_chunks": len(chunks), "empty_pages": empty_pages, "context": context,
    }, indent=2))
    return chunks, empty_pages


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-words", type=int, default=config.CHUNK_WORDS)
    ap.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP)
    ap.add_argument("--out", default=str(config.INDEX_DIR))
    ap.add_argument("--context", action="store_true", help="prepend the document title to every chunk")
    a = ap.parse_args()
    chunks, empty = build_index(config.CORPUS_DIR, a.out, a.chunk_words, a.overlap, a.context)
    print(f"{len(chunks)} chunks indexed -> {a.out}")
    if empty:
        print(f"WARNING: {len(empty)} pages had no extractable text (scanned?): {empty[:5]}...")
