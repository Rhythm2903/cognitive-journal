"""
database.py — Local SQLite persistence layer for MindReframer.
All data is stored locally. No data leaves the machine.
Save this file in the ROOT of your project folder.
"""

import sqlite3
import os
import csv
import io
from datetime import datetime, date, timedelta

DB_DIR  = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(DB_DIR, "mindreframer.db")


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create / migrate tables. Call once at app startup."""
    conn = get_connection()
    c = conn.cursor()

    c.execute("""
        CREATE TABLE IF NOT EXISTS journal_entries (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp           TEXT NOT NULL,
            raw_text            TEXT NOT NULL,
            overall_distortion  TEXT,
            overall_confidence  REAL,
            mood                INTEGER DEFAULT NULL
        )
    """)

    # Migrate: add mood column if upgrading from older DB
    try:
        c.execute("ALTER TABLE journal_entries ADD COLUMN mood INTEGER DEFAULT NULL")
    except sqlite3.OperationalError:
        pass  # column already exists

    c.execute("""
        CREATE TABLE IF NOT EXISTS sentence_results (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            entry_id            INTEGER NOT NULL,
            sentence            TEXT NOT NULL,
            distortion          TEXT,
            confidence          REAL,
            reframe_suggestion  TEXT,
            FOREIGN KEY (entry_id) REFERENCES journal_entries(id)
        )
    """)

    conn.commit()
    conn.close()


def save_entry(raw_text: str, sentence_results: list,
               overall_distortion: str, overall_confidence: float,
               mood: int = None) -> int:
    conn = get_connection()
    c = conn.cursor()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    c.execute("""
        INSERT INTO journal_entries (timestamp, raw_text, overall_distortion, overall_confidence, mood)
        VALUES (?, ?, ?, ?, ?)
    """, (timestamp, raw_text, overall_distortion, overall_confidence, mood))
    entry_id = c.lastrowid

    for row in sentence_results:
        c.execute("""
            INSERT INTO sentence_results (entry_id, sentence, distortion, confidence, reframe_suggestion)
            VALUES (?, ?, ?, ?, ?)
        """, (
            entry_id,
            row.get("sentence", ""),
            row.get("distortion_detected"),
            row.get("confidence"),
            row.get("reframe_suggestion", "")
        ))

    conn.commit()
    conn.close()
    return entry_id


def get_all_entries(limit: int = 50):
    conn = get_connection()
    c = conn.cursor()
    c.execute("""
        SELECT id, timestamp, raw_text, overall_distortion, overall_confidence, mood
        FROM journal_entries
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))
    rows = [dict(r) for r in c.fetchall()]
    conn.close()
    return rows


def get_sentence_results_for_entry(entry_id: int):
    conn = get_connection()
    c = conn.cursor()
    c.execute("""
        SELECT sentence, distortion, confidence, reframe_suggestion
        FROM sentence_results
        WHERE entry_id = ?
        ORDER BY id ASC
    """, (entry_id,))
    rows = [dict(r) for r in c.fetchall()]
    conn.close()
    return rows


def get_distortion_frequency(days: int = 30):
    conn = get_connection()
    c = conn.cursor()
    cutoff = f"datetime('now', '-{days} days')"
    c.execute(f"""
        SELECT overall_distortion, COUNT(*) as cnt
        FROM journal_entries
        WHERE overall_distortion IS NOT NULL
          AND overall_distortion != 'Balanced Thought'
          AND timestamp >= {cutoff}
        GROUP BY overall_distortion
        ORDER BY cnt DESC
    """)
    rows = {r["overall_distortion"]: r["cnt"] for r in c.fetchall()}
    conn.close()
    return rows


def get_daily_entry_counts(days: int = 30):
    conn = get_connection()
    c = conn.cursor()
    cutoff = f"datetime('now', '-{days} days')"
    c.execute(f"""
        SELECT DATE(timestamp) as day, COUNT(*) as cnt
        FROM journal_entries
        WHERE timestamp >= {cutoff}
        GROUP BY day
        ORDER BY day ASC
    """)
    rows = [(r["day"], r["cnt"]) for r in c.fetchall()]
    conn.close()
    return rows


def get_daily_mood_averages(days: int = 30):
    """Returns list of (date_str, avg_mood) for days that have mood data."""
    conn = get_connection()
    c = conn.cursor()
    cutoff = f"datetime('now', '-{days} days')"
    c.execute(f"""
        SELECT DATE(timestamp) as day, AVG(mood) as avg_mood
        FROM journal_entries
        WHERE mood IS NOT NULL
          AND timestamp >= {cutoff}
        GROUP BY day
        ORDER BY day ASC
    """)
    rows = [(r["day"], round(r["avg_mood"], 2)) for r in c.fetchall()]
    conn.close()
    return rows


def get_streak() -> int:
    """
    Returns the current consecutive journaling streak in days.
    A day counts if at least one entry exists.
    """
    conn = get_connection()
    c = conn.cursor()
    c.execute("""
        SELECT DISTINCT DATE(timestamp) as day
        FROM journal_entries
        ORDER BY day DESC
    """)
    days = [r["day"] for r in c.fetchall()]
    conn.close()

    if not days:
        return 0

    streak = 0
    check  = date.today()
    day_set = set(days)

    # Allow today OR yesterday as the streak start (entry may not have happened yet today)
    if str(check) not in day_set:
        check = check - timedelta(days=1)

    while str(check) in day_set:
        streak += 1
        check  -= timedelta(days=1)

    return streak


def export_entries_csv(limit: int = 500) -> bytes:
    """Returns all entries as UTF-8 CSV bytes for download."""
    entries = get_all_entries(limit=limit)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "timestamp", "mood", "overall_distortion", "overall_confidence", "raw_text"])
    for e in entries:
        writer.writerow([
            e["id"], e["timestamp"], e.get("mood", ""),
            e["overall_distortion"] or "Balanced",
            e["overall_confidence"] or "",
            e["raw_text"].replace("\n", " ")
        ])
    return buf.getvalue().encode("utf-8")


def delete_all_data():
    conn = get_connection()
    c = conn.cursor()
    c.execute("DELETE FROM sentence_results")
    c.execute("DELETE FROM journal_entries")
    conn.commit()
    conn.close()