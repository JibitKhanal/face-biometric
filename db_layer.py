"""
db.py — SQLite database layer for attendance system.
Tables: persons, face_samples, attendance_log, cloud_sync_queue
"""

import sqlite3
import json
import uuid
from datetime import datetime
from pathlib import Path
from contextlib import contextmanager

DB_PATH = Path(__file__).parent / "db" / "attendance.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS persons (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    employee_id TEXT UNIQUE,
    department  TEXT DEFAULT '',
    role        TEXT DEFAULT '',
    email       TEXT DEFAULT '',
    phone       TEXT DEFAULT '',
    active      INTEGER DEFAULT 1,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    notes       TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS face_samples (
    id          TEXT PRIMARY KEY,
    person_id   TEXT NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    image_path  TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    label_index INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS attendance_log (
    id            TEXT PRIMARY KEY,
    person_id     TEXT REFERENCES persons(id),
    person_name   TEXT NOT NULL,
    employee_id   TEXT DEFAULT '',
    event         TEXT NOT NULL,   -- DETECTED | UNKNOWN
    confidence    REAL DEFAULT 0,
    snapshot_path TEXT DEFAULT '',
    synced        INTEGER DEFAULT 0,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cloud_sync_queue (
    id         TEXT PRIMARY KEY,
    log_id     TEXT NOT NULL,
    payload    TEXT NOT NULL,     -- JSON
    attempts   INTEGER DEFAULT 0,
    last_try   TEXT DEFAULT '',
    synced     INTEGER DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_attendance_created  ON attendance_log(created_at);
CREATE INDEX IF NOT EXISTS idx_attendance_person   ON attendance_log(person_id);
CREATE INDEX IF NOT EXISTS idx_face_person         ON face_samples(person_id);
CREATE INDEX IF NOT EXISTS idx_sync_unsynced       ON cloud_sync_queue(synced);
"""

@contextmanager
def get_db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def init_db():
    with get_db() as conn:
        conn.executescript(SCHEMA)
    # Default settings
    defaults = {
        "cloud_endpoint":    "",
        "cloud_api_key":     "",
        "cloud_port":        "5001",
        "cloud_enabled":     "0",
        "confidence_thresh": "0.5",
        "unknown_label":     "UNKNOWN",
        "snapshot_on_detect":"1",
        "sync_interval_sec": "10",
    }
    with get_db() as conn:
        for k, v in defaults.items():
            conn.execute(
                "INSERT OR IGNORE INTO settings(key,value) VALUES(?,?)", (k, v))

def now_iso():
    return datetime.now().isoformat()

# ── Person CRUD ────────────────────────────────────────────────────────────

def create_person(name, employee_id="", department="", role="", email="", phone="", notes=""):
    pid = str(uuid.uuid4())
    with get_db() as conn:
        conn.execute("""
            INSERT INTO persons(id,name,employee_id,department,role,email,phone,active,created_at,updated_at,notes)
            VALUES(?,?,?,?,?,?,?,1,?,?,?)
        """, (pid, name, employee_id or str(uuid.uuid4())[:8].upper(),
              department, role, email, phone, now_iso(), now_iso(), notes))
    return pid

def get_all_persons(active_only=False):
    with get_db() as conn:
        q = "SELECT p.*, COUNT(f.id) as sample_count FROM persons p LEFT JOIN face_samples f ON f.person_id=p.id"
        if active_only:
            q += " WHERE p.active=1"
        q += " GROUP BY p.id ORDER BY p.name"
        return [dict(r) for r in conn.execute(q).fetchall()]

def get_person(pid):
    with get_db() as conn:
        r = conn.execute("SELECT * FROM persons WHERE id=?", (pid,)).fetchone()
        return dict(r) if r else None

def update_person(pid, **kwargs):
    allowed = {"name","employee_id","department","role","email","phone","active","notes"}
    fields = {k: v for k, v in kwargs.items() if k in allowed}
    if not fields:
        return
    fields["updated_at"] = now_iso()
    sets = ", ".join(f"{k}=?" for k in fields)
    vals = list(fields.values()) + [pid]
    with get_db() as conn:
        conn.execute(f"UPDATE persons SET {sets} WHERE id=?", vals)

def delete_person(pid):
    with get_db() as conn:
        # face_samples cascade, get image paths first
        rows = conn.execute("SELECT image_path FROM face_samples WHERE person_id=?", (pid,)).fetchall()
        paths = [r["image_path"] for r in rows]
        conn.execute("DELETE FROM persons WHERE id=?", (pid,))
    return paths

# ── Face samples CRUD ──────────────────────────────────────────────────────

def add_face_sample(person_id, image_path, label_index):
    sid = str(uuid.uuid4())
    with get_db() as conn:
        conn.execute("""
            INSERT INTO face_samples(id,person_id,image_path,created_at,label_index)
            VALUES(?,?,?,?,?)
        """, (sid, person_id, image_path, now_iso(), label_index))
    return sid

def get_face_samples(person_id):
    with get_db() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM face_samples WHERE person_id=? ORDER BY created_at", (person_id,)).fetchall()]

def delete_face_sample(sample_id):
    with get_db() as conn:
        r = conn.execute("SELECT image_path FROM face_samples WHERE id=?", (sample_id,)).fetchone()
        path = r["image_path"] if r else None
        conn.execute("DELETE FROM face_samples WHERE id=?", (sample_id,))
    return path

def get_all_face_samples():
    with get_db() as conn:
        return [dict(r) for r in conn.execute("""
            SELECT f.*, p.name as person_name
            FROM face_samples f JOIN persons p ON p.id=f.person_id
            WHERE p.active=1
            ORDER BY f.person_id
        """).fetchall()]

def rebuild_label_indices():
    """Reassign sequential integer labels used by the recognizer."""
    with get_db() as conn:
        persons = conn.execute("SELECT id FROM persons WHERE active=1 ORDER BY id").fetchall()
        for idx, p in enumerate(persons):
            conn.execute("UPDATE face_samples SET label_index=? WHERE person_id=?",
                         (idx, p["id"]))

# ── Attendance log ─────────────────────────────────────────────────────────

def log_attendance(person_id, person_name, employee_id, event, confidence=0.0, snapshot_path=""):
    lid = str(uuid.uuid4())
    with get_db() as conn:
        conn.execute("""
            INSERT INTO attendance_log(id,person_id,person_name,employee_id,event,confidence,snapshot_path,synced,created_at)
            VALUES(?,?,?,?,?,?,?,0,?)
        """, (lid, person_id, person_name, employee_id, event, confidence, snapshot_path, now_iso()))
    return lid

def get_attendance_log(limit=200, person_id=None, date_from=None, date_to=None):
    with get_db() as conn:
        q = "SELECT * FROM attendance_log WHERE 1=1"
        params = []
        if person_id:
            q += " AND person_id=?"; params.append(person_id)
        if date_from:
            q += " AND created_at>=?"; params.append(date_from)
        if date_to:
            q += " AND created_at<=?"; params.append(date_to)
        q += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        return [dict(r) for r in conn.execute(q, params).fetchall()]

def mark_synced(log_ids: list):
    if not log_ids:
        return
    with get_db() as conn:
        conn.executemany("UPDATE attendance_log SET synced=1 WHERE id=?",
                         [(i,) for i in log_ids])

# ── Cloud sync queue ───────────────────────────────────────────────────────

def enqueue_sync(log_id, payload: dict):
    qid = str(uuid.uuid4())
    with get_db() as conn:
        conn.execute("""
            INSERT INTO cloud_sync_queue(id,log_id,payload,attempts,synced,created_at)
            VALUES(?,?,?,0,0,?)
        """, (qid, log_id, json.dumps(payload), now_iso()))

def get_pending_sync(limit=50):
    with get_db() as conn:
        return [dict(r) for r in conn.execute("""
            SELECT * FROM cloud_sync_queue WHERE synced=0 AND attempts<5
            ORDER BY created_at LIMIT ?
        """, (limit,)).fetchall()]

def mark_queue_synced(qid):
    with get_db() as conn:
        conn.execute("UPDATE cloud_sync_queue SET synced=1 WHERE id=?", (qid,))

def increment_attempt(qid):
    with get_db() as conn:
        conn.execute("UPDATE cloud_sync_queue SET attempts=attempts+1, last_try=? WHERE id=?",
                     (now_iso(), qid))

# ── Settings ───────────────────────────────────────────────────────────────

def get_setting(key, default=""):
    with get_db() as conn:
        r = conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return r["value"] if r else default

def set_setting(key, value):
    with get_db() as conn:
        conn.execute("INSERT OR REPLACE INTO settings(key,value) VALUES(?,?)", (key, str(value)))

def get_all_settings():
    with get_db() as conn:
        return {r["key"]: r["value"] for r in conn.execute("SELECT * FROM settings").fetchall()}
