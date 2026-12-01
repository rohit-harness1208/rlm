"""
RLM Utilities
=============
Helper functions for file loading and text splitting.
"""

import re
import os
import tiktoken


def load_file(path: str) -> str:
    """
    Read and return the full text content of a file.

    Args:
        path: Absolute or relative path to a text file.

    Returns:
        The file contents as a single string.

    Raises:
        FileNotFoundError: If the path does not exist.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def split_text(text: str, chunk_size: int = 4000, model: str = "cl100k_base") -> list[str]:
    """
    Split text into chunks of approximately `chunk_size` tokens.

    Uses tiktoken to count tokens so chunks align with LLM context limits.

    Args:
        text:       The input text to split.
        chunk_size: Maximum number of tokens per chunk.
        model:      Tiktoken encoding name (default: cl100k_base).

    Returns:
        A list of text chunks, each ≤ chunk_size tokens.
    """
    enc = tiktoken.get_encoding(model)
    tokens = enc.encode(text)

    chunks = []
    for i in range(0, len(tokens), chunk_size):
        chunk_tokens = tokens[i : i + chunk_size]
        chunks.append(enc.decode(chunk_tokens))

    return chunks


def split_by_source(
    corpus: str,
    max_chunk_chars: int = 100_000,
    sub_chunk_tokens: int = 20_000,
) -> list[dict]:
    """
    Split a corpus produced by ingest_pdfs.py into per-document chunks,
    then further sub-split any document whose text exceeds `max_chunk_chars`
    so no single agent ever receives a massive context.

    The ingestion script writes each document with a header block:
        ================================================================================
        SOURCE: <filename>
        ================================================================================

    Args:
        corpus:           Full corpus text.
        max_chunk_chars:  Documents larger than this are split into sub-chunks.
                          Default 100,000 chars (~25K tokens) keeps each agent
                          under ~30K tokens including the system prompt.
        sub_chunk_tokens: Token budget per sub-chunk for oversized documents.
                          Default 20,000 tokens → ~3-6s per agent at gpt-5.4 speeds.

    Returns:
        list of {"name": str, "text": str} dicts sorted by descending size
        so the heaviest agents start immediately.
    """
    pattern = re.compile(
        r"={40,}\nSOURCE:\s*(.+?)\n={40,}\n",
        re.MULTILINE,
    )

    matches = list(pattern.finditer(corpus))
    if not matches:
        return [{"name": "corpus", "text": corpus}]

    chunks: list[dict] = []
    for i, match in enumerate(matches):
        name = match.group(1).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(corpus)
        text = corpus[start:end].strip()
        if not text:
            continue

        if len(text) <= max_chunk_chars:
            chunks.append({"name": name, "text": text})
        else:
            # Sub-split oversized document into token-bounded chunks
            sub_texts = split_text(text, chunk_size=sub_chunk_tokens)
            total = len(sub_texts)
            for idx, sub in enumerate(sub_texts, 1):
                chunks.append({
                    "name": f"{name} (part {idx}/{total})",
                    "text": sub,
                })

    # Largest first so the heaviest agents start immediately
    chunks.sort(key=lambda c: len(c["text"]), reverse=True)
    return chunks
