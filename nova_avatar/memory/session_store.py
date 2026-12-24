"""SQLite session memory: participants, attributed turns, notes and rolling summaries.

Methods are synchronous; async callers wrap them in ``asyncio.to_thread``.
"""

import sqlite3
import string
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

type Role = Literal["user", "nova"]
type NoteKind = Literal["fact", "topic", "open_question", "decision", "preference"]

_SCHEMA: Final = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS session (
    id TEXT PRIMARY KEY, created_at REAL NOT NULL, unnamed_count INTEGER NOT NULL DEFAULT 0,
    summary_text TEXT, summary_through_turn_id INTEGER
);
CREATE TABLE IF NOT EXISTS participant (
    session_id TEXT NOT NULL REFERENCES session(id) ON DELETE CASCADE,
    label TEXT NOT NULL, label_key TEXT NOT NULL, display_name TEXT, created_at REAL NOT NULL,
    PRIMARY KEY (session_id, label_key)
);
CREATE TABLE IF NOT EXISTS turn (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES session(id) ON DELETE CASCADE,
    role TEXT NOT NULL, speaker TEXT, text TEXT NOT NULL,
    is_interrupted INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS note (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES session(id) ON DELETE CASCADE,
    kind TEXT NOT NULL, text TEXT NOT NULL, speaker TEXT, created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS turn_session ON turn(session_id, id);
"""


@dataclass(frozen=True, slots=True)
class Participant:
    label: str
    display_name: str | None


@dataclass(frozen=True, slots=True)
class Turn:
    id: int
    role: Role
    speaker: str | None
    text: str
    is_interrupted: bool
    created_at: float


@dataclass(frozen=True, slots=True)
class Note:
    kind: NoteKind
    text: str
    speaker: str | None
    created_at: float


@dataclass(frozen=True, slots=True)
class Summary:
    text: str
    covers_through_turn_id: int


def _key(name: str) -> str:
    return " ".join(name.split()).casefold()


def _unnamed_label(ordinal: int) -> str:
    letters = string.ascii_uppercase
    return f"Participant {letters[ordinal] if ordinal < len(letters) else ordinal + 1}"


def _turn(row: sqlite3.Row) -> Turn:
    return Turn(
        id=row["id"],
        role=row["role"],
        speaker=row["speaker"],
        text=row["text"],
        is_interrupted=bool(row["is_interrupted"]),
        created_at=row["created_at"],
    )


class SessionStore:
    def __init__(self, database_path: Path) -> None:
        database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._connection = sqlite3.connect(database_path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA journal_mode = WAL")
        self._connection.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def _query(self, sql: str, parameters: tuple[object, ...] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._connection.execute(sql, parameters).fetchall()

    def create_session(self) -> str:
        session_id = uuid.uuid4().hex
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO session (id, created_at) VALUES (?, ?)", (session_id, time.time())
            )
        return session_id

    def add_participant(self, session_id: str, name: str | None) -> Participant:
        clean_name = " ".join(name.split()) if name is not None else ""
        with self._lock, self._connection:
            if clean_name:
                existing = self._connection.execute(
                    "SELECT label, display_name FROM participant"
                    " WHERE session_id = ? AND label_key = ?",
                    (session_id, _key(clean_name)),
                ).fetchone()
                if existing is not None:
                    return Participant(existing["label"], existing["display_name"])
                label, display_name = clean_name, clean_name
            else:
                row = self._connection.execute(
                    "SELECT unnamed_count FROM session WHERE id = ?", (session_id,)
                ).fetchone()
                ordinal = row["unnamed_count"] if row is not None else 0
                self._connection.execute(
                    "UPDATE session SET unnamed_count = unnamed_count + 1 WHERE id = ?",
                    (session_id,),
                )
                label, display_name = _unnamed_label(ordinal), None
            self._connection.execute(
                "INSERT INTO participant (session_id, label, label_key, display_name, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (session_id, label, _key(label), display_name, time.time()),
            )
        return Participant(label, display_name)

    def rename_participant(self, session_id: str, label: str, name: str) -> Participant:
        """Give an unnamed participant a name; merges into an existing participant of that name."""
        target = self.add_participant(session_id, name)
        if _key(target.label) == _key(label):
            return target
        with self._lock, self._connection:
            for table in ("turn", "note"):
                self._connection.execute(
                    f"UPDATE {table} SET speaker = ? WHERE session_id = ? AND speaker = ?",
                    (target.label, session_id, label),
                )
            self._connection.execute(
                "DELETE FROM participant WHERE session_id = ? AND label_key = ?",
                (session_id, _key(label)),
            )
        return target

    def participants(self, session_id: str) -> tuple[Participant, ...]:
        rows = self._query(
            "SELECT label, display_name FROM participant WHERE session_id = ? ORDER BY created_at",
            (session_id,),
        )
        return tuple(Participant(row["label"], row["display_name"]) for row in rows)

    def add_turn(
        self,
        session_id: str,
        role: Role,
        speaker: str | None,
        text: str,
        is_interrupted: bool = False,
    ) -> Turn | None:
        clean_text = text.strip()
        if not clean_text:
            return None
        created_at = time.time()
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "INSERT INTO turn (session_id, role, speaker, text, is_interrupted, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, role, speaker, clean_text, int(is_interrupted), created_at),
            )
        turn_id = cursor.lastrowid
        assert turn_id is not None  # AUTOINCREMENT insert always yields a rowid
        return Turn(turn_id, role, speaker, clean_text, is_interrupted, created_at)

    def recent_turns(self, session_id: str, limit: int) -> tuple[Turn, ...]:
        rows = self._query(
            "SELECT * FROM turn WHERE session_id = ? ORDER BY id DESC LIMIT ?", (session_id, limit)
        )
        return tuple(_turn(row) for row in reversed(rows))

    def turns_by_speaker(self, session_id: str, speaker: str, limit: int) -> tuple[Turn, ...]:
        rows = self._query(
            "SELECT * FROM turn WHERE session_id = ? AND speaker = ? COLLATE NOCASE"
            " ORDER BY id DESC LIMIT ?",
            (session_id, speaker, limit),
        )
        return tuple(_turn(row) for row in reversed(rows))

    def turns_after(self, session_id: str, turn_id: int) -> tuple[Turn, ...]:
        rows = self._query(
            "SELECT * FROM turn WHERE session_id = ? AND id > ? ORDER BY id", (session_id, turn_id)
        )
        return tuple(_turn(row) for row in rows)

    def add_note(self, session_id: str, kind: NoteKind, text: str, speaker: str | None) -> Note:
        note = Note(kind, text.strip(), speaker, time.time())
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO note (session_id, kind, text, speaker, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (session_id, note.kind, note.text, note.speaker, note.created_at),
            )
        return note

    def notes(self, session_id: str) -> tuple[Note, ...]:
        rows = self._query(
            "SELECT kind, text, speaker, created_at FROM note WHERE session_id = ? ORDER BY id",
            (session_id,),
        )
        return tuple(
            Note(row["kind"], row["text"], row["speaker"], row["created_at"]) for row in rows
        )

    def set_summary(self, session_id: str, summary: Summary) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "UPDATE session SET summary_text = ?, summary_through_turn_id = ? WHERE id = ?",
                (summary.text, summary.covers_through_turn_id, session_id),
            )

    def summary(self, session_id: str) -> Summary | None:
        rows = self._query(
            "SELECT summary_text, summary_through_turn_id FROM session WHERE id = ?", (session_id,)
        )
        row = next(iter(rows), None)
        if row is None or row["summary_text"] is None:
            return None
        return Summary(row["summary_text"], row["summary_through_turn_id"])

    def delete_session(self, session_id: str) -> None:
        with self._lock, self._connection:
            self._connection.execute("DELETE FROM session WHERE id = ?", (session_id,))
