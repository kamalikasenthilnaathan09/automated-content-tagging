"""Expanded dataset acquisition and mapping module for Elsevier OA CC-BY Corpus.

This module provides reproducible streaming extraction and schema normalization
for arbitrary sample sizes from the remote Elsevier OA CC-BY zip archive.
It ensures that:
- Article body text sentences are sorted strictly by `startOffset` to preserve
  the natural narrative and section ordering.
- Original author keywords are preserved unmodified in `original_keywords`.
- Normalized lowercase tokens are stored in `tags` and `existing_tags`.
- Scopus subject area codes and ASJC codes are parsed and preserved.
"""

from __future__ import annotations

import io
import json
import os
import struct
import time
import zipfile
import zlib
from pathlib import Path
from typing import Any

import pandas as pd
import requests

DEFAULT_ELSEVIER_ZIP_URL: str = (
    "https://elsevier.digitalcommonsdata.com/public-api/zip/zm33cdndxs/download/3"
)


class HttpRangeReader(io.RawIOBase):
    """File-like streaming reader that retrieves byte ranges over HTTP without downloading the full archive."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Persevex-AI/1.0"
        })
        r = self.session.get(url, stream=True)
        r.raise_for_status()
        self.final_url = r.url
        self.length = int(r.headers.get("Content-Length", 0))
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.length + offset
        else:
            raise ValueError(f"Invalid whence argument: {whence}")
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, b: bytearray | memoryview) -> int:
        if self.pos >= self.length:
            return 0
        size = len(b)
        end = min(self.pos + size - 1, self.length - 1)
        headers = {"Range": f"bytes={self.pos}-{end}"}
        r = self.session.get(self.final_url, headers=headers)
        r.raise_for_status()
        data = r.content
        n = len(data)
        b[:n] = data
        self.pos += n
        return n


class StreamBuffer:
    """Buffered wrapper over a compressed stream for extracting zip entries."""

    def __init__(self, stream: Any, chunk_size: int = 262144) -> None:
        self.stream = stream
        self.chunk_size = chunk_size
        self.buf = b""

    def read_exact(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.stream.read(max(self.chunk_size, n - len(self.buf)))
            if not chunk:
                break
            self.buf += chunk
        res = self.buf[:n]
        self.buf = self.buf[n:]
        return res

    def push_back(self, data: bytes) -> None:
        self.buf = data + self.buf


def reconstruct_ordered_body(body_entries: list[dict[str, Any]]) -> str:
    """Sort body sentences by startOffset and join them into a continuous text.

    Parameters
    ----------
    body_entries : list[dict[str, Any]]
        List of raw sentence dictionaries from Elsevier JSON 'body_text'.

    Returns
    -------
    str
        Continuous article text in linear reading and section order.
    """
    if not isinstance(body_entries, list):
        return ""

    # Sort strictly by startOffset (with endOffset fallback)
    sorted_sentences = sorted(
        [s for s in body_entries if isinstance(s, dict) and s.get("sentence")],
        key=lambda s: (
            s.get("startOffset") if s.get("startOffset") is not None else 0,
            s.get("endOffset") if s.get("endOffset") is not None else 0,
        ),
    )

    clean_sentences = [
        s["sentence"].strip() for s in sorted_sentences if s.get("sentence") and s["sentence"].strip()
    ]
    return " ".join(clean_sentences)


def map_raw_article_doc(doc: dict[str, Any], fallback_id: str = "") -> dict[str, Any]:
    """Normalize a raw Elsevier JSON article into the standardized project schema.

    Parameters
    ----------
    doc : dict[str, Any]
        Raw JSON object representing an article.
    fallback_id : str
        Fallback identifier if 'docId' is missing.

    Returns
    -------
    dict[str, Any]
        Normalized record matching the project's schema.
    """
    doc_id = doc.get("docId") or fallback_id
    meta = doc.get("metadata", {})
    title = meta.get("title", "") or ""

    # Body text: sorted by startOffset
    body_entries = doc.get("body_text", [])
    body = reconstruct_ordered_body(body_entries)

    # Abstract text
    raw_abstract = doc.get("abstract", "")
    if isinstance(raw_abstract, str):
        abstract = raw_abstract.strip()
    elif isinstance(raw_abstract, list):
        abstract = " ".join(
            [s.get("sentence", "").strip() for s in raw_abstract if isinstance(s, dict) and s.get("sentence")]
        )
    else:
        abstract = ""

    # Original author keywords (unmodified strings)
    raw_keywords = meta.get("keywords")
    if isinstance(raw_keywords, list):
        original_keywords = [str(k).strip() for k in raw_keywords if str(k).strip()]
    elif isinstance(raw_keywords, str) and raw_keywords.strip():
        original_keywords = [raw_keywords.strip()]
    else:
        original_keywords = []

    # Normalized lowercase tags
    normalized_tags = [k.lower() for k in original_keywords]

    # Subject areas & ASJC codes
    raw_subj = meta.get("subjareas")
    subjareas = (
        [str(s).strip() for s in raw_subj if str(s).strip()]
        if isinstance(raw_subj, list)
        else []
    )

    raw_asjc = meta.get("asjc")
    asjc_codes = (
        [str(c).strip() for c in raw_asjc if str(c).strip()]
        if isinstance(raw_asjc, list)
        else []
    )

    pub_year = meta.get("pub_year")

    return {
        "post_id": doc_id,
        "title": title,
        "body": body,
        "abstract": abstract,
        "tags": json.dumps(normalized_tags),
        "existing_tags": json.dumps(normalized_tags),
        "original_keywords": json.dumps(original_keywords),
        "subject_areas": json.dumps(subjareas),
        "asjc_codes": json.dumps(asjc_codes),
        "publication_year": pub_year,
    }
