"""
The order of the study screens and the researcher's remote controls, shared by views/study.py (the
participant screen) and views/admin.py (the researcher's dashboard in a second tab).

Remote controls: the dashboard writes "next", "back" or "end" into sessions.control; the study screen
checks it every second, acts on it and clears it. The column is added here (ALTER TABLE) the first time
it is needed, so db.py's schema stays as it is.

Testing only: STUDY_FAST=1 in the environment divides every study timer by 20 (the 8-minute chat
becomes 24 s); STUDY_FAST=N with N >= 2 divides them by N instead (e.g. 4, so the 10-s sensor windows
still fill a baseline). Leave it unset for real sessions.
"""
import os

import db
from config import (BASELINE_CHAT_SEC, BASELINE_REST_SEC, CHAT_SEC, QUIZ_SEC, REST_CHAT_SEC, REST_SEC)



def _fast(value):
    try:
        n = float(value)
    except (TypeError, ValueError):
        return 1
    return 20 if n == 1 else max(n, 1)


FAST = _fast(os.environ.get("STUDY_FAST"))

# Every screen of a session, in order: (phase name, block). Blocks 1 and 2 are the two chats; the
# baseline steps carry the block whose baseline they record. (name, block) is unique, so the last
# phase stored in the database tells where a session is.
STEPS = [("welcome", 0), ("sensors", 0),
         ("baseline_rest", 1), ("baseline_chat", 1), ("intro_chat", 1), ("chat", 1), ("quiz", 1), ("form", 1),
         ("rest", 2), ("intro_chat", 2), ("chat", 2), ("quiz", 2), ("form", 2),   # no warm-up chat before chat 2
         ("form4", 0), ("debrief", 0)]
PLAN_STEPS = {"intro_chat", "chat", "quiz", "form"}     # steps that belong to a chat (condition, topic, label)
DURATIONS = {"baseline_rest": BASELINE_REST_SEC, "baseline_chat": BASELINE_CHAT_SEC, "rest": REST_SEC,
             "warmup_chat": REST_CHAT_SEC, "chat": CHAT_SEC, "quiz": QUIZ_SEC}
LABELS = {"welcome": "Welcome and Form 1", "sensors": "Sensors", "baseline_rest": "Calm baseline (rest)",
          "baseline_chat": "Calm baseline (warm-up chat)", "intro_chat": "Before chat {block}",
          "chat": "Chat {block}", "quiz": "Quiz {block}", "form": "Form {form}", "rest": "Rest",
          "warmup_chat": "Warm-up chat (new baseline)", "form4": "Form 4 (comparison)", "debrief": "Debrief"}
CONTROLS = ("next", "back", "end")


def duration(name):
    """Seconds a timed step lasts (None for untimed steps), after the STUDY_FAST divisor."""
    sec = DURATIONS.get(name)
    return None if sec is None else max(sec / FAST, 3)


def step_index(name, block):
    try:
        return STEPS.index((name, int(block or 0)))
    except ValueError:
        return None


def label(name, block):
    return LABELS.get(name, name).format(block=block, form=(block or 0) + 1)


# ---------------------------------------------------------------- remote controls (sessions.control)
_ready = False


def _ensure_column():
    global _ready
    if _ready:
        return
    with db.connect() as con:
        cols = [r[1] for r in con.execute("PRAGMA table_info(sessions)").fetchall()]
        if "control" not in cols:
            con.execute("ALTER TABLE sessions ADD COLUMN control TEXT")
    _ready = True


def request(session_id, action):
    """Dashboard side: ask the study screen to go to the next step, back one step, or end the session."""
    assert action in CONTROLS
    _ensure_column()
    db.update_session(session_id, control=action)


def pending(session_id):
    _ensure_column()
    row = db._one("SELECT control FROM sessions WHERE session_id=?", (session_id,))
    return row["control"] if row else None


def take(session_id):
    """Study-screen side: returns the waiting control (or None) and clears it."""
    _ensure_column()
    with db.connect() as con:
        row = con.execute("SELECT control FROM sessions WHERE session_id=?", (session_id,)).fetchone()
        if row and row["control"]:
            con.execute("UPDATE sessions SET control=NULL WHERE session_id=?", (session_id,))
            return row["control"]
    return None


def clear(session_id):
    _ensure_column()
    db.update_session(session_id, control=None)
