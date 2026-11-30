"""
Picks the messages shown in Part E of Forms 2 and 3 (section 5 of the study plan).

Rule: only the user messages where the detected emotion (emotion_used) changed from the previous one. At most 5;
if there are more, the 5 biggest changes. If nothing changed, 2 random user messages (seeded by the session ID,
so a reload shows the same ones). Participants are never told why these messages were picked.

How a "change" is measured: each emotion has a rough place on a valence (negative-positive) and arousal
(calm-worked up) map, both from -1 to 1. The size of a change is the straight-line distance between the two
places. Neutral and Unknown both sit at the centre and mean "nothing in particular", so moving between them is not
a change. The chat starts from Neutral, so a first message with a real emotion counts as a change.
"""
import math
import random

import db

# emotion -> (valence, arousal); a small, hand-made map, only used to rank changes
EMOTION_MAP = {
    "Frustrated": (-0.7, 0.7),
    "Anxious": (-0.6, 0.8),
    "Under pressure": (-0.3, 0.8),
    "Confused": (-0.4, 0.3),
    "Interested": (0.6, 0.5),
    "Bored": (-0.4, -0.6),
    "Tired": (-0.2, -0.8),
    "Calm": (0.4, -0.5),
    "Neutral": (0.0, 0.0),
    "Unknown": (0.0, 0.0),
}
_CENTRE = {"Neutral", "Unknown"}


def change_size(a, b):
    """Distance between two emotions on the valence/arousal map."""
    (v1, a1), (v2, a2) = EMOTION_MAP.get(a, (0, 0)), EMOTION_MAP.get(b, (0, 0))
    return math.hypot(v1 - v2, a1 - a2)


def _changed(prev, now):
    return now != prev and not (now in _CENTRE and prev in _CENTRE)


def select_messages(session_id, phase_id, k=5, seed=None):
    """[{"message_id", "content", "detected_emotion"}] in chat order. detected_emotion is for the log only and is
    never shown to participants."""
    detected = {s["message_id"]: s["emotion_used"] for s in db.get_emotion_steps(session_id, phase_id)}
    user = [m for m in db.get_messages(session_id, phase_id) if m["role"] == "user"]

    changes, prev = [], "Neutral"
    for order, m in enumerate(user):
        emotion = detected.get(m["id"])
        if emotion is None:          # no emotion step for this message (should not happen)
            continue
        if _changed(prev, emotion):
            changes.append((change_size(prev, emotion), order, m))
        prev = emotion

    if changes:
        picked = sorted(changes, key=lambda c: (-c[0], c[1]))[:k]
        chosen = [m for _, _, m in sorted(picked, key=lambda c: c[1])]
    else:
        rng = random.Random(str(session_id) if seed is None else seed)
        chosen = sorted(rng.sample(user, min(2, len(user))), key=lambda m: m["id"])
    return [{"message_id": m["id"], "content": m["content"], "detected_emotion": detected.get(m["id"])}
            for m in chosen]
