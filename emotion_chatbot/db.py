"""
SQLite database for the study: one file (data/study.db) that holds everything.

Who writes what
  sensor_bridge.py  -> sensor_windows (one row per signal every 10 s, stamped with wall-clock time)
  the study screens -> participants, sessions, phases, baselines, messages, emotion_steps, llm_calls,
                       quiz_results, form_responses, notes
  the lab chat      -> llm_calls (kind "lab")

All times are Unix seconds (time.time()). The sensor bridge does not need to know which session is
running: the app finds a session's sensor data by the start/end times of its phases.
Every function opens its own short connection, so the bridge, the study screen and the admin
dashboard can use the same file at the same time (WAL mode).
"""
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager

import pandas as pd

from config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS participants (
    pid TEXT PRIMARY KEY, group_name TEXT, is_pilot INTEGER DEFAULT 0, created_at REAL,
    excluded_reason TEXT);
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY, pid TEXT, group_name TEXT, started_at REAL, ended_at REAL,
    status TEXT DEFAULT 'running', current_phase TEXT, test_mode INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS phases (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, name TEXT, block INTEGER,
    condition TEXT, topic TEXT, chatbot_label TEXT, started_at REAL, ended_at REAL);
CREATE TABLE IF NOT EXISTS sensor_windows (
    id INTEGER PRIMARY KEY AUTOINCREMENT, t REAL, source TEXT, signal TEXT, value REAL, quality REAL);
CREATE INDEX IF NOT EXISTS ix_sensor_t ON sensor_windows (t);
CREATE TABLE IF NOT EXISTS baselines (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, block INTEGER, signal TEXT,
    mean REAL, sd REAL, n INTEGER, t0 REAL, t1 REAL, created_at REAL);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, phase_id INTEGER, role TEXT,
    content TEXT, t REAL);
CREATE TABLE IF NOT EXISTS emotion_steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, phase_id INTEGER, message_id INTEGER,
    t REAL, packet_json TEXT, response_json TEXT, emotion TEXT, confidence REAL, emotion_used TEXT,
    seen_by_chatbot INTEGER, words_only INTEGER DEFAULT 0, model TEXT, latency_s REAL, error TEXT);
CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, phase_id INTEGER, message_id INTEGER,
    kind TEXT, t REAL, model TEXT, request_json TEXT, response_text TEXT, latency_s REAL,
    error TEXT, meta_json TEXT);
CREATE TABLE IF NOT EXISTS quiz_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, block INTEGER, quiz TEXT,
    answers_json TEXT, score INTEGER, n_questions INTEGER, started_at REAL, ended_at REAL,
    timed_out INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS form_responses (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, pid TEXT, form TEXT, block INTEGER,
    answers_json TEXT, t REAL);
CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, t REAL, text TEXT);
CREATE TABLE IF NOT EXISTS study_state (
    key TEXT PRIMARY KEY, value TEXT, updated_at REAL);
CREATE TABLE IF NOT EXISTS raw_records (
    t REAL, source TEXT, stream TEXT, data TEXT);
CREATE INDEX IF NOT EXISTS ix_rawrec_t ON raw_records (t);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, phase_id INTEGER, t REAL, kind TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS raw_samples (
    t REAL, source TEXT, stream TEXT, v1 REAL, v2 REAL, v3 REAL);
CREATE INDEX IF NOT EXISTS ix_raw_t ON raw_samples (t);
"""
TABLES = ["participants", "sessions", "phases", "sensor_windows", "baselines", "messages",
          "emotion_steps", "llm_calls", "quiz_results", "form_responses", "notes", "raw_samples", "raw_records", "events",
          "study_state"]


@contextmanager
def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db():
    with connect() as con:
        con.execute("PRAGMA journal_mode=WAL")
        con.executescript(SCHEMA)


def _rows(sql, args=()):
    with connect() as con:
        return [dict(r) for r in con.execute(sql, args).fetchall()]


def _one(sql, args=()):
    rows = _rows(sql, args)
    return rows[0] if rows else None


def _insert(table, **values):
    cols = ", ".join(values)
    marks = ", ".join("?" for _ in values)
    with connect() as con:
        return con.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", list(values.values())).lastrowid


def _json(x):
    return None if x is None else json.dumps(x, ensure_ascii=False, default=str)


def frame(sql, args=()):
    """Any query as a DataFrame (used by the admin dashboard and analysis.py)."""
    with connect() as con:
        return pd.read_sql_query(sql, con, params=args)


# ---------------------------------------------------------------- participants and sessions
def upsert_participant(pid, group_name, is_pilot=False):
    with connect() as con:
        con.execute("INSERT INTO participants (pid, group_name, is_pilot, created_at) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(pid) DO UPDATE SET group_name=excluded.group_name, is_pilot=excluded.is_pilot",
                    (pid, group_name, int(is_pilot), time.time()))


# ---------------------------------------------------------------- group rotation (state kept in study_state)
def _state_key(is_pilot):
    return "last_group_pilot" if is_pilot else "last_group_study"


def peek_next_group(is_pilot, groups):
    """The group the next new participant will get: the one after the last group handed out (G1 first).
    Pilots rotate on their own counter so they do not shift the real participants' order."""
    row = _one("SELECT value FROM study_state WHERE key=?", (_state_key(is_pilot),))
    last = row["value"] if row else None
    return groups[(groups.index(last) + 1) % len(groups)] if last in groups else groups[0]


def assign_group(pid, is_pilot, groups):
    """Group of this participant: the stored one if they were seen before, otherwise the next in the rotation
    (saved at once, in one transaction, so two screens can never hand out the same turn)."""
    with connect() as con:
        con.execute("BEGIN IMMEDIATE")
        row = con.execute("SELECT group_name FROM participants WHERE pid=?", (pid,)).fetchone()
        if row and row["group_name"]:
            return row["group_name"]
        key = _state_key(is_pilot)
        last = con.execute("SELECT value FROM study_state WHERE key=?", (key,)).fetchone()
        last = last["value"] if last else None
        group = groups[(groups.index(last) + 1) % len(groups)] if last in groups else groups[0]
        now = time.time()
        con.execute("INSERT INTO study_state (key, value, updated_at) VALUES (?, ?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                    (key, group, now))
        con.execute("INSERT INTO participants (pid, group_name, is_pilot, created_at) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(pid) DO UPDATE SET group_name=excluded.group_name, is_pilot=excluded.is_pilot",
                    (pid, group, int(is_pilot), now))
        return group


def reset_group_rotation():
    """Start the group cycle again: the next new participant (and the next new pilot) gets G1.
    Participants who already have a group keep it."""
    with connect() as con:
        con.execute("DELETE FROM study_state WHERE key IN ('last_group_study', 'last_group_pilot')")


def summary():
    """A short overview of what is stored: rows per table, people, sessions and raw data per stream."""
    out = {}
    with connect() as con:
        q = lambda sql, a=(): [dict(r) for r in con.execute(sql, a).fetchall()]
        out["tables"] = []
        for t in TABLES:
            row = con.execute(f"SELECT COUNT(*) AS n FROM {t}").fetchone()
            out["tables"].append({"table": t, "rows": row["n"]})
        out["participants"] = q("SELECT CASE WHEN is_pilot THEN 'pilot' ELSE 'study' END AS kind, group_name AS grp, "
                                "COUNT(*) AS n FROM participants GROUP BY kind, grp ORDER BY kind, grp")
        out["sessions"] = q("SELECT status, COUNT(*) AS n, SUM(test_mode) AS test_mode FROM sessions GROUP BY status")
        out["raw"] = q("SELECT source, stream, COUNT(*) AS n, MIN(t) AS first, MAX(t) AS last FROM raw_samples "
                       "GROUP BY source, stream ORDER BY source, stream")
        out["raw"] += q("SELECT source, stream, COUNT(*) AS n, MIN(t) AS first, MAX(t) AS last FROM raw_records "
                        "GROUP BY source, stream")
        out["rotation"] = {r["key"]: r["value"] for r in q("SELECT key, value FROM study_state")}
    out["size_mb"] = round(sum(p.stat().st_size for p in DB_PATH.parent.glob(DB_PATH.name + "*")) / 1e6, 1)
    return out


def get_participant(pid):
    return _one("SELECT * FROM participants WHERE pid=?", (pid,))


def set_excluded(pid, reason):
    with connect() as con:
        con.execute("UPDATE participants SET excluded_reason=? WHERE pid=?", (reason, pid))


def create_session(pid, group_name, test_mode=False):
    session_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    _insert("sessions", session_id=session_id, pid=pid, group_name=group_name, started_at=time.time(),
            status="running", current_phase="welcome", test_mode=int(test_mode))
    return session_id


def get_session(session_id):
    return _one("SELECT * FROM sessions WHERE session_id=?", (session_id,))


def list_sessions():
    return _rows("SELECT * FROM sessions ORDER BY started_at DESC")


def update_session(session_id, **fields):
    sets = ", ".join(f"{k}=?" for k in fields)
    with connect() as con:
        con.execute(f"UPDATE sessions SET {sets} WHERE session_id=?", [*fields.values(), session_id])


# ---------------------------------------------------------------- phases (one row per step of a session)
def start_phase(session_id, name, block=0, condition=None, topic=None, chatbot_label=None):
    update_session(session_id, current_phase=name)
    return _insert("phases", session_id=session_id, name=name, block=block, condition=condition, topic=topic,
                   chatbot_label=chatbot_label, started_at=time.time())


def end_phase(phase_id):
    with connect() as con:
        con.execute("UPDATE phases SET ended_at=? WHERE id=? AND ended_at IS NULL", (time.time(), phase_id))


def get_phase(phase_id):
    return _one("SELECT * FROM phases WHERE id=?", (phase_id,))


def get_phases(session_id):
    return _rows("SELECT * FROM phases WHERE session_id=? ORDER BY id", (session_id,))


# ---------------------------------------------------------------- sensor windows (written by sensor_bridge.py)
def insert_sensor_windows(rows):
    """rows: iterable of dicts with t, signal, value, quality and optionally source."""
    data = [(r["t"], r.get("source", ""), r["signal"],
             None if r.get("value") is None else float(r["value"]),
             None if r.get("quality") is None else float(r["quality"])) for r in rows]
    if not data:
        return
    with connect() as con:
        con.executemany("INSERT INTO sensor_windows (t, source, signal, value, quality) VALUES (?, ?, ?, ?, ?)", data)


def get_sensor_windows(t0, t1, signals=None):
    """Windows with t0 <= t <= t1 as a DataFrame (t, source, signal, value, quality), oldest first."""
    sql, args = "SELECT t, source, signal, value, quality FROM sensor_windows WHERE t >= ? AND t <= ?", [t0, t1]
    if signals:
        sql += f" AND signal IN ({', '.join('?' for _ in signals)})"
        args += list(signals)
    return frame(sql + " ORDER BY t", args)


def latest_sensor_windows():
    """Most recent window per signal (for the 'is every signal coming in?' check)."""
    return frame("SELECT s.signal, s.t, s.value, s.quality, s.source FROM sensor_windows s "
                 "JOIN (SELECT signal, MAX(t) AS t FROM sensor_windows GROUP BY signal) m "
                 "ON s.signal = m.signal AND s.t = m.t ORDER BY s.signal")


# ---------------------------------------------------------------- raw samples (every device reading, as it arrives)
def insert_raw_samples(rows):
    """rows: (source, Sample) pairs. Vector values (acc x,y,z; gaze x,y) go into v1..v3."""
    data, records = [], []
    for source, s in rows:
        v = s.value
        if isinstance(v, dict):                   # a whole device record (e.g. every Gazepoint field)
            records.append((float(s.t), source, s.stream, json.dumps(v, separators=(",", ":"))))
            continue
        vals = list(v)[:3] if isinstance(v, (tuple, list)) else [v]
        vals = [None if x is None or x != x else float(x) for x in vals] + [None] * (3 - len(vals))
        data.append((float(s.t), source, s.stream, *vals))
    if not data and not records:
        return
    with connect() as con:
        con.executemany("INSERT INTO raw_samples (t, source, stream, v1, v2, v3) VALUES (?, ?, ?, ?, ?, ?)", data)
        con.executemany("INSERT INTO raw_records (t, source, stream, data) VALUES (?, ?, ?, ?)", records)


def log_event(session_id, phase_id, kind, detail=None):
    """A participant action with its time, e.g. a quiz answer chosen or changed."""
    with connect() as con:
        con.execute("INSERT INTO events (session_id, phase_id, t, kind, detail) VALUES (?, ?, ?, ?, ?)",
                    (session_id, phase_id, time.time(), kind, _json(detail) if detail is not None else None))


def get_raw_samples(t0, t1=None, streams=None):
    """Raw samples with t >= t0 (and <= t1) as a DataFrame (t, source, stream, v1, v2, v3), oldest first."""
    sql, args = "SELECT t, source, stream, v1, v2, v3 FROM raw_samples WHERE t >= ?", [t0]
    if t1 is not None:
        sql += " AND t <= ?"
        args.append(t1)
    if streams:
        sql += f" AND stream IN ({', '.join('?' for _ in streams)})"
        args += list(streams)
    return frame(sql + " ORDER BY t", args)


# ---------------------------------------------------------------- baselines
def save_baseline(session_id, block, stats, t0, t1):
    """stats: signal -> {"mean", "sd", "n"}. Replaces any earlier baseline for this session and block."""
    now = time.time()
    with connect() as con:
        con.execute("DELETE FROM baselines WHERE session_id=? AND block=?", (session_id, block))
        con.executemany("INSERT INTO baselines (session_id, block, signal, mean, sd, n, t0, t1, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [(session_id, block, s, v.get("mean"), v.get("sd"), v.get("n"), t0, t1, now)
                         for s, v in stats.items()])


def get_baseline(session_id, block):
    """signal -> {"mean", "sd", "n"}; empty dict if none was saved."""
    return {r["signal"]: {"mean": r["mean"], "sd": r["sd"], "n": r["n"]}
            for r in _rows("SELECT * FROM baselines WHERE session_id=? AND block=?", (session_id, block))}


# ---------------------------------------------------------------- chat
def add_message(session_id, phase_id, role, content):
    return _insert("messages", session_id=session_id, phase_id=phase_id, role=role, content=content, t=time.time())


def get_messages(session_id, phase_id=None):
    if phase_id is None:
        return _rows("SELECT * FROM messages WHERE session_id=? ORDER BY id", (session_id,))
    return _rows("SELECT * FROM messages WHERE session_id=? AND phase_id=? ORDER BY id", (session_id, phase_id))


def add_emotion_step(session_id, phase_id, message_id, packet, response, emotion, confidence, emotion_used,
                     seen_by_chatbot, model, latency_s, error=None, words_only=False):
    return _insert("emotion_steps", session_id=session_id, phase_id=phase_id, message_id=message_id, t=time.time(),
                   packet_json=_json(packet), response_json=_json(response), emotion=emotion, confidence=confidence,
                   emotion_used=emotion_used, seen_by_chatbot=int(bool(seen_by_chatbot)), words_only=int(words_only),
                   model=model, latency_s=latency_s, error=error)


def get_emotion_steps(session_id=None, phase_id=None):
    sql, args = "SELECT * FROM emotion_steps WHERE words_only=0", []
    if session_id:
        sql, args = sql + " AND session_id=?", args + [session_id]
    if phase_id:
        sql, args = sql + " AND phase_id=?", args + [phase_id]
    return _rows(sql + " ORDER BY id", args)


def log_llm_call(session_id, phase_id, kind, model, request, response_text, latency_s, error=None,
                 message_id=None, meta=None):
    """kind: 'emotion' (LLM call 1), 'reply' (LLM call 2), 'warmup', 'tone' or 'lab'.
    request: the exact messages list sent (system prompt included)."""
    return _insert("llm_calls", session_id=session_id, phase_id=phase_id, message_id=message_id, kind=kind,
                   t=time.time(), model=model, request_json=_json(request), response_text=response_text,
                   latency_s=latency_s, error=error, meta_json=_json(meta))


def get_llm_calls(session_id=None, limit=500):
    if session_id:
        return _rows("SELECT * FROM llm_calls WHERE session_id=? ORDER BY id DESC LIMIT ?", (session_id, limit))
    return _rows("SELECT * FROM llm_calls ORDER BY id DESC LIMIT ?", (limit,))


# ---------------------------------------------------------------- quiz, forms, notes
def save_quiz(session_id, block, quiz, answers, score, n_questions, started_at, timed_out=False):
    return _insert("quiz_results", session_id=session_id, block=block, quiz=quiz, answers_json=_json(answers),
                   score=score, n_questions=n_questions, started_at=started_at, ended_at=time.time(),
                   timed_out=int(timed_out))


def get_quiz_results(session_id):
    return _rows("SELECT * FROM quiz_results WHERE session_id=? ORDER BY block", (session_id,))


def save_form(session_id, pid, form, block, answers):
    return _insert("form_responses", session_id=session_id, pid=pid, form=form, block=block,
                   answers_json=_json(answers), t=time.time())


def get_forms(session_id):
    return _rows("SELECT * FROM form_responses WHERE session_id=? ORDER BY id", (session_id,))


def add_note(session_id, text):
    return _insert("notes", session_id=session_id, t=time.time(), text=text)


def get_notes(session_id):
    return _rows("SELECT * FROM notes WHERE session_id=? ORDER BY id", (session_id,))


# ---------------------------------------------------------------- data management
def delete_participant(pid):
    """Removes everything stored for one participant (they may ask for this at any time).
    Sensor windows have no participant column; the rows inside their sessions' time span are removed too."""
    sessions = [s["session_id"] for s in _rows("SELECT session_id FROM sessions WHERE pid=?", (pid,))]
    with connect() as con:
        for sid in sessions:
            span = con.execute("SELECT MIN(started_at), MAX(COALESCE(ended_at, started_at)) FROM phases "
                               "WHERE session_id=?", (sid,)).fetchone()
            if span and span[0]:
                con.execute("DELETE FROM sensor_windows WHERE t >= ? AND t <= ?", (span[0], span[1]))
                con.execute("DELETE FROM raw_samples WHERE t >= ? AND t <= ?", (span[0], span[1]))
                con.execute("DELETE FROM raw_records WHERE t >= ? AND t <= ?", (span[0], span[1]))
            for table in ("events", "phases", "baselines", "messages", "emotion_steps", "llm_calls", "quiz_results",
                          "form_responses", "notes", "sessions"):
                con.execute(f"DELETE FROM {table} WHERE session_id=?", (sid,))
        con.execute("DELETE FROM form_responses WHERE pid=?", (pid,))
        con.execute("DELETE FROM participants WHERE pid=?", (pid,))
    return len(sessions)


SESSION_TABLES = ["sessions", "phases", "baselines", "messages", "emotion_steps", "llm_calls", "quiz_results",
                  "form_responses", "notes", "events"]
SENSOR_TABLES = ["sensor_windows", "raw_samples", "raw_records"]


def participant_db_path(session_id):
    s = get_session(session_id)
    return DB_PATH.parent / "participants" / f"{s['pid']}_{session_id}.db"


def save_participant_db(session_id):
    """One SQLite file per session with only that participant's rows: the same tables as study.db, plus every
    sensor row recorded between the session's first and last step. Overwrites an earlier copy."""
    s = get_session(session_id)
    span = _one("SELECT MIN(started_at) AS t0, MAX(COALESCE(ended_at, started_at)) AS t1 FROM phases "
                "WHERE session_id=?", (session_id,))
    path = participant_db_path(session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    if tmp.exists():
        tmp.unlink()
    new = sqlite3.connect(tmp)
    new.executescript(SCHEMA)
    new.close()
    with connect() as con:
        con.execute("ATTACH DATABASE ? AS p", (str(tmp),))
        cols = lambda t: [r[1] for r in con.execute(f"PRAGMA p.table_info({t})")]
        copy = lambda t, where, args: con.execute(
            f"INSERT INTO p.{t} ({', '.join(cols(t))}) SELECT {', '.join(cols(t))} FROM main.{t} WHERE {where}", args)
        copy("participants", "pid=?", (s["pid"],))
        for t in SESSION_TABLES:
            copy(t, "session_id=?", (session_id,))
        if span and span["t0"]:
            for t in SENSOR_TABLES:
                copy(t, "t >= ? AND t <= ?", (span["t0"], span["t1"]))
        con.commit()
        con.execute("DETACH DATABASE p")
    tmp.replace(path)
    return path


def save_participant_db_async(session_id):
    """save_participant_db in the background, so the participant's screen does not wait for it."""
    import threading

    def run():
        try:
            save_participant_db(session_id)
        except Exception as e:
            add_note(session_id, f"[auto] Could not save the participant database: {e}")
    threading.Thread(target=run, daemon=False).start()


def export_csv(folder):
    """Writes every table to <folder>/<table>.csv and returns the paths."""
    from pathlib import Path
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for table in TABLES:
        p = folder / f"{table}.csv"
        frame(f"SELECT * FROM {table}").to_csv(p, index=False)
        paths.append(p)
    return paths


init_db()
