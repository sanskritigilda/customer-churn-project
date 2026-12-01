"""Execute the named SQL queries in sql/analysis_queries.sql.

Using SQLite for the headline analytics means the dashboard and the notebook
genuinely rely on SQL rather than only listing SQL in the tech stack.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pandas as pd

from config import CLEAN_CSV, DB_PATH, SQL_FILE

QUERY_PATTERN = re.compile(r"^-- name:\s*([A-Za-z0-9_]+)\s*$", re.MULTILINE)


def get_queries(sql_file: Path = SQL_FILE) -> dict[str, str]:
    """Parse `-- name: query_name` sections from the SQL file."""
    text = Path(sql_file).read_text(encoding="utf-8")
    matches = list(QUERY_PATTERN.finditer(text))
    if not matches:
        raise ValueError(f"No named queries found in {sql_file}")

    queries: dict[str, str] = {}
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        queries[match.group(1)] = text[start:end].strip().rstrip(";").strip()
    return queries


def ensure_database(db_path: Path = DB_PATH) -> None:
    """Create the SQLite database on first run so cloud deployments work."""
    if Path(db_path).exists():
        return
    from database.create_database import build_database

    build_database(db_path=db_path, clean_csv=CLEAN_CSV)


def run_query(name: str, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Run a named query and return its result as a DataFrame."""
    queries = get_queries()
    if name not in queries:
        raise KeyError(f"Unknown query '{name}'. Available: {sorted(queries)}")
    ensure_database(db_path)
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(queries[name], conn)


def run_all(db_path: Path = DB_PATH) -> dict[str, pd.DataFrame]:
    """Run every named query (useful for smoke tests)."""
    return {name: run_query(name, db_path) for name in get_queries()}
