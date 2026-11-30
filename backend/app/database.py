"""SQLite persistence layer for Automated Content Tagging backend.

Persevex AI/ML Internship - Milestone 6A
Stores submitted articles, predictions, review queue items, and editor feedback.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "app.db"


def get_db_path(custom_path: Path | str | None = None) -> Path:
    """Resolve database path, ensuring parent directories exist."""
    path = Path(custom_path) if custom_path else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def get_connection(db_path: Path | str | None = None) -> Generator[sqlite3.Connection, None, None]:
    """Context manager establishing and safely closing an SQLite connection."""
    resolved_path = get_db_path(db_path)
    conn = sqlite3.connect(str(resolved_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: Path | str | None = None) -> None:
    """Initialize SQLite database tables and indexes."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS articles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                word_count INTEGER NOT NULL,
                predicted_tags TEXT NOT NULL,
                top_confidence REAL NOT NULL,
                review_recommended INTEGER NOT NULL,
                review_reason TEXT,
                status TEXT NOT NULL DEFAULT 'pending',
                editor_decisions TEXT,
                created_at TEXT NOT NULL,
                reviewed_at TEXT
            );
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_articles_status ON articles(status);"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_articles_review ON articles(review_recommended);"
        )
        conn.commit()


def save_article(article_data: dict[str, Any], db_path: Path | str | None = None) -> int:
    """Insert a processed article and its predictions into SQLite.

    Parameters
    ----------
    article_data : dict[str, Any]
        Dictionary with title, body, word_count, predicted_tags, top_confidence,
        review_recommended, review_reason, status.
    db_path : Path | str | None
        Optional database path override.

    Returns
    -------
    int
        Auto-increment primary key ID of the created article record.
    """
    now_iso = datetime.now(timezone.utc).isoformat()
    tags_json = json.dumps(article_data.get("predicted_tags", []))
    status = article_data.get("status")
    if not status:
        status = "pending" if article_data.get("review_recommended", False) else "approved"

    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO articles (
                title, body, word_count, predicted_tags, top_confidence,
                review_recommended, review_reason, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                article_data["title"],
                article_data["body"],
                article_data.get("word_count", 0),
                tags_json,
                article_data.get("top_confidence", 0.0),
                1 if article_data.get("review_recommended", False) else 0,
                article_data.get("review_reason"),
                status,
                now_iso,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_article_by_id(article_id: int, db_path: Path | str | None = None) -> dict[str, Any] | None:
    """Fetch a single article record by ID."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM articles WHERE id = ?;", (article_id,)
        ).fetchone()
        if not row:
            return None
        return _row_to_dict(row)


def get_all_articles(limit: int = 50, q: str | None = None, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Retrieve all submitted articles, ordered by ID descending, with optional search query.

    Parameters
    ----------
    limit : int
        Maximum number of article records to return (default: 50).
    q : str | None
        Optional search term to filter by ID, title, body, predicted tags, or status.
    db_path : Path | str | None
        Optional database path override.

    Returns
    -------
    list[dict[str, Any]]
        List of matching articles regardless of review status.
    """
    init_db(db_path)
    with get_connection(db_path) as conn:
        if q and q.strip():
            clean_q = q.strip()
            like_term = f"%{clean_q}%"
            id_val = None
            if clean_q.isdigit():
                id_val = int(clean_q)
            elif clean_q.startswith("#") and clean_q[1:].isdigit():
                id_val = int(clean_q[1:])

            if id_val is not None:
                query = """
                SELECT * FROM articles
                WHERE id = ? OR title LIKE ? OR body LIKE ? OR predicted_tags LIKE ? OR status LIKE ?
                ORDER BY id DESC LIMIT ?;
                """
                rows = conn.execute(query, (id_val, like_term, like_term, like_term, like_term, limit)).fetchall()
            else:
                query = """
                SELECT * FROM articles
                WHERE title LIKE ? OR body LIKE ? OR predicted_tags LIKE ? OR status LIKE ?
                ORDER BY id DESC LIMIT ?;
                """
                rows = conn.execute(query, (like_term, like_term, like_term, like_term, limit)).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM articles ORDER BY id DESC LIMIT ?;", (limit,)
            ).fetchall()
        return [_row_to_dict(r) for r in rows]


def get_review_queue(status: str | None = None, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Retrieve articles in the review queue.

    Parameters
    ----------
    status : str | None
        Optional filter: 'pending', 'approved', 'rejected', or 'all'.
        If None or 'pending', returns all articles with status == 'pending'.

    Returns
    -------
    list[dict[str, Any]]
        List of matching article dictionaries.
    """
    init_db(db_path)
    with get_connection(db_path) as conn:
        if status and status.lower() != "all":
            query = "SELECT * FROM articles WHERE status = ? ORDER BY id DESC;"
            rows = conn.execute(query, (status.lower(),)).fetchall()
        elif status and status.lower() == "all":
            query = "SELECT * FROM articles ORDER BY id DESC;"
            rows = conn.execute(query).fetchall()
        else:
            # Default: pending items or items flagged for review
            query = "SELECT * FROM articles WHERE status = 'pending' OR review_recommended = 1 ORDER BY id DESC;"
            rows = conn.execute(query).fetchall()

        return [_row_to_dict(r) for r in rows]


def update_editor_decision(
    article_id: int,
    decision: str,
    accepted_tags: list[str],
    rejected_tags: list[str],
    notes: str | None = None,
    db_path: Path | str | None = None,
) -> bool:
    """Save editor review decisions and update article status.

    Parameters
    ----------
    article_id : int
        Article primary key.
    decision : str
        'approved' or 'rejected'.
    accepted_tags : list[str]
        List of confirmed tag codes.
    rejected_tags : list[str]
        List of rejected tag codes.
    notes : str | None
        Optional editor notes.
    db_path : Path | str | None
        Optional database path override.

    Returns
    -------
    bool
        True if record was found and updated, False otherwise.
    """
    decision_data = {
        "decision": decision.lower(),
        "accepted_tags": accepted_tags,
        "rejected_tags": rejected_tags,
        "notes": notes,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    decision_json = json.dumps(decision_data)
    now_iso = datetime.now(timezone.utc).isoformat()
    new_status = "approved" if decision.lower() == "approved" else "rejected"

    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE articles
            SET status = ?, editor_decisions = ?, reviewed_at = ?
            WHERE id = ?;
            """,
            (new_status, decision_json, now_iso, article_id),
        )
        conn.commit()
        return cursor.rowcount > 0


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Helper converting an SQLite row to a standardized dictionary."""
    d = dict(row)
    try:
        d["predicted_tags"] = json.loads(d["predicted_tags"])
    except Exception:
        d["predicted_tags"] = []

    if d["editor_decisions"]:
        try:
            d["editor_decisions"] = json.loads(d["editor_decisions"])
        except Exception:
            pass

    d["review_recommended"] = bool(d["review_recommended"])
    return d
