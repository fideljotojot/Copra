"""Local assessment metadata storage; photos are never stored here."""

import json
from pathlib import Path
import sqlite3


def _connect(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.execute(
        "CREATE TABLE IF NOT EXISTS assessments "
        "(id INTEGER PRIMARY KEY AUTOINCREMENT, entry TEXT NOT NULL)"
    )
    return connection


def load_history(path: Path) -> list[dict]:
    connection = _connect(path)
    try:
        return [json.loads(row[0]) for row in connection.execute(
            "SELECT entry FROM assessments ORDER BY id DESC LIMIT 50"
        )]
    finally:
        connection.close()


def append_history(path: Path, entry: dict) -> None:
    connection = _connect(path)
    try:
        with connection:
            connection.execute("INSERT INTO assessments (entry) VALUES (?)", (json.dumps(entry),))
            connection.execute(
                "DELETE FROM assessments WHERE id NOT IN "
                "(SELECT id FROM assessments ORDER BY id DESC LIMIT 50)"
            )
    finally:
        connection.close()


def delete_history(path: Path) -> None:
    connection = _connect(path)
    try:
        with connection:
            connection.execute("DELETE FROM assessments")
    finally:
        connection.close()
