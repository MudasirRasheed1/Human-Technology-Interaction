"""
The emotion step (sections 6.3-6.6 of the study plan): LLM call 1 at every user message.

1. compute_baseline: each person's calm average and SD per signal, from the warm-up (1 min rest + 3 min chat).
2. signal_snapshot: the latest value of every signal compared with that baseline (z-scores, trend, quality).
3. build_packet: the data packet of section 6.5 (signals + recent messages + previous emotion).
4. detect_emotion: sends the packet with the section 6.4 prompt and checks the JSON answer.
5. run_emotion_step: all of the above, logged, in both conditions (only the emotion-aware chatbot uses it).

Baselines are stored per block: block 1 = the first warm-up (before chat 1), block 2 = the rest warm-up
(before chat 2). If a signal has no block-2 baseline, the block-1 baseline is used for it.
"""
import json
import math
import re
import time

from openai import OpenAI

import db
from config import CONFIDENCE_MIN, EMOTION_HISTORY, EMOTION_MODEL, QUALITY_MIN, SENSOR_STEP_SEC, STUDY_SIGNALS
from llm import api_key_present, chat_create
from study_content import EMOTIONS

# Section 6.4, word for word (line breaks restored from the PDF layout).
EMOTION_SYSTEM_PROMPT = """You are the emotion-reading step of a study chatbot. You never talk to the user.
You read body-sensor data and the conversation, and decide how the user feels right now.

HOW THE DATA WAS MADE
- The user wears an ECG chest strap and a PPG sensor on the wrist. A desk eye tracker
  below the screen follows their eyes.
- Before the chat we recorded 4 minutes of the user calm (1 min resting + 3 min easy chat).
  For each value we saved its average and its spread (SD). This is the user's personal baseline.
- Every 10 seconds each value is computed over the last 30 seconds (60 seconds for heart-rate variability).
- now = the raw value in its own unit.
- z = (now - baseline_mean) / baseline_sd. z = 0 means the same as their calm self.
  Guide: |z| under 1 = normal variation, 1 to 1.5 = clear change, 1.5 or more = strong change.
- trend_z = the z-scores of the last 3 windows, oldest first.
- quality = share of clean data in the window, 0 to 1. Treat quality under 0.6 as unreliable.
- Eye-tracker values are measured only while the user looks at the screen, not while typing.
- Room light is fixed, so pupil changes are not caused by light.

WHAT EACH SIGNAL MEANS
- heart_rate_bpm (ECG): rises with stress, effort or excitement; falls when relaxed or tired.
  Typing raises it slightly.
- rmssd_ms and pnn50_pct (ECG, heart-rate variability): fall with stress; rise when relaxed.
- ppg_amplitude (PPG, relative units): pulse strength at the wrist. Falls with stress and arousal.
- pupil_mm (eye tracker): rises with mental effort and arousal; falls with tiredness or boredom.
- fixation_ms (eye tracker): longer when focused or reading something hard; shorter when bored or distracted.
- blinks_per_min (eye tracker): rise with tiredness or boredom; fall with hard concentration.
- Heart and eye signals show how worked up, how hard thinking and how tired someone is.
  None of them show good vs bad. Use the user's words for good vs bad and
  for what the feeling is about.

WHAT TO DO
1. Body: is the user more worked up than baseline? Thinking harder? More tired?
   Trust changes where several signals agree and quality is good. Ignore one small change on its own.
2. Words: read the latest message and the recent conversation. Positive or negative?
   What is it about: being stuck, a deadline or exam, not understanding, curiosity?
3. Combine both and pick ONE emotion from this list:
   Frustrated, Anxious, Confused, Under pressure, Interested, Bored, Tired, Calm, Neutral, Unknown.
4. If most body data is unreliable, or body and words clearly disagree, choose Unknown or give low confidence.
5. You are told the previous emotion. Change it only if the data shows a real change.

Answer with JSON only:
{"emotion": "<one from the list>", "confidence": <0 to 1>,
 "body_summary": "<one short sentence>", "words_summary": "<one short sentence>",
 "reason": "<one or two sentences naming the signals and words you used>"}"""

WORDS_ONLY_NOTE = "No body data is available for this message. Judge from the words only."
LOOKBACK_SEC = 45            # the current value must be at most this old
MESSAGE_CHARS = 400          # recent messages are cut to this length in the packet
# decimals per signal: beats, milliseconds, percent and blinks are shown with 1 decimal, indexes with 2
_ONE_DECIMAL = {"heart_rate_bpm", "rmssd_ms", "pnn50_pct", "pulse_arrival_ms", "fixation_ms", "blinks_per_min"}
_client = None


# ---------------------------------------------------------------- baseline and current values
def _usable(df):
    """Rows with a value and good quality."""
    df = df.dropna(subset=["value", "quality"])
    return df[df["quality"] >= QUALITY_MIN]


def compute_baseline(session_id, block, t0, t1):
    """Average and SD of every signal between t0 and t1 (good-quality windows only), saved for this block.
    sd is None when it is 0 or fewer than 3 windows were usable (no z-scores then). Returns signal -> stats."""
    df = _usable(db.get_sensor_windows(t0, t1, STUDY_SIGNALS))
    stats = {}
    for signal, g in df.groupby("signal"):
        values = g["value"].astype(float)
        sd = float(values.std(ddof=1)) if len(values) >= 3 else None
        if sd is not None and (math.isnan(sd) or sd <= 0):
            sd = None
        stats[signal] = {"mean": float(values.mean()), "sd": sd, "n": int(len(values))}
    db.save_baseline(session_id, block, stats, t0, t1)
    return stats


def _baseline(session_id, block):
    """This block's baseline; a signal with no usable SD here (e.g. the rest was cut short) falls back to
    the previous block's baseline."""
    base = db.get_baseline(session_id, block)
    if block > 1:
        for signal, stats in db.get_baseline(session_id, block - 1).items():
            if base.get(signal, {}).get("sd") in (None, 0):
                base[signal] = stats
    return base


def _round(signal, x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(float(x), 1 if signal in _ONE_DECIMAL else 2)


def _z(value, stats):
    if not stats or stats.get("sd") in (None, 0) or stats.get("mean") is None:
        return None
    return round((value - stats["mean"]) / stats["sd"], 1)


def signal_snapshot(session_id, block, now=None):
    """signal -> {now, baseline_mean, baseline_sd, z, trend_z, quality} from the latest windows.
    Signals with no window in the last LOOKBACK_SEC are left out; z is None without a baseline SD.
    trend_z = z of the last 3 windows, oldest first."""
    now = time.time() if now is None else now
    base = _baseline(session_id, block)
    # enough history for 3 windows even if the newest is LOOKBACK_SEC old
    df = db.get_sensor_windows(now - LOOKBACK_SEC - 3 * SENSOR_STEP_SEC, now, STUDY_SIGNALS).dropna(subset=["value"])
    snapshot = {}
    for signal in STUDY_SIGNALS:
        g = df[df["signal"] == signal]
        if g.empty or g["t"].iloc[-1] < now - LOOKBACK_SEC:
            continue
        last, stats = g.iloc[-1], base.get(signal) or {}
        quality = None if last["quality"] is None or math.isnan(last["quality"]) else round(float(last["quality"]), 2)
        snapshot[signal] = {
            "now": _round(signal, last["value"]),
            "baseline_mean": _round(signal, stats.get("mean")),
            "baseline_sd": _round(signal, stats.get("sd")),
            "z": _z(float(last["value"]), stats),
            "trend_z": [_z(float(v), stats) for v in g["value"].iloc[-3:]],
            "quality": quality,
        }
    return snapshot


# ---------------------------------------------------------------- the data packet (section 6.5)
def _clock(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def _cut(text, n=MESSAGE_CHARS):
    text = str(text or "")
    return text if len(text) <= n else text[:n].rstrip() + "..."


def build_packet(session_id, block, chat_started_at, history, previous_emotion, include_signals=True, now=None):
    """The user message of LLM call 1. history: [{"role", "content"}, ...] ending with the latest user message.
    include_signals=False gives the words-only packet of section 6.6 (no body data, with a note saying so)."""
    now = time.time() if now is None else now
    packet = {"time_in_chat": _clock(now - chat_started_at),
              "previous_emotion": previous_emotion,
              "signals": signal_snapshot(session_id, block, now) if include_signals else {}}
    if not include_signals:
        packet["note"] = WORDS_ONLY_NOTE
    packet["recent_messages"] = [{"role": m["role"], "text": _cut(m["content"])}
                                 for m in history[:-1][-EMOTION_HISTORY:]]
    packet["latest_message"] = _cut(history[-1]["content"], 2000) if history else ""
    return packet


def words_only_packet(packet):
    """A logged packet with the body data removed (for the section 6.6 rerun)."""
    out = {k: v for k, v in packet.items() if k not in ("signals", "note", "recent_messages", "latest_message")}
    out.update({"signals": {}, "note": WORDS_ONLY_NOTE, "recent_messages": packet.get("recent_messages", []),
                "latest_message": packet.get("latest_message", "")})
    return out


# ---------------------------------------------------------------- LLM call 1
def _result(emotion="Unknown", confidence=0.0, body="", words="", reason="", raw="", request=None, model="",
            latency=0.0, error=None):
    emotion = next((e for e in EMOTIONS if e.lower() == str(emotion).strip().lower()), "Unknown")
    try:
        confidence = min(1.0, max(0.0, float(confidence)))
    except (TypeError, ValueError):
        confidence = 0.0
    used = emotion if confidence >= CONFIDENCE_MIN else "Unknown"
    return {"emotion": emotion, "confidence": round(confidence, 2), "body_summary": str(body or ""),
            "words_summary": str(words or ""), "reason": str(reason or ""), "emotion_used": used, "raw": raw,
            "request": request, "model": model, "latency_s": round(latency, 2), "error": error}


def detect_emotion(packet, test_mode=False):
    """LLM call 1. Never raises: on any error the emotion is Unknown and 'error' says why, so the chat continues.
    test_mode=True makes no API call and returns a simple rule-based guess (for trying the app without a key)."""
    request = [{"role": "system", "content": EMOTION_SYSTEM_PROMPT},
               {"role": "user", "content": json.dumps(packet, indent=1, ensure_ascii=False)}]
    if test_mode:
        return _fake_detect(packet, request)
    global _client
    start = time.time()
    raw = ""
    try:
        if not api_key_present():
            raise RuntimeError("OPENAI_API_KEY is empty")
        _client = _client or OpenAI()
        response = chat_create(_client, {"temperature": 0, "reasoning_effort": "low"}, model=EMOTION_MODEL,
                               response_format={"type": "json_object"}, max_completion_tokens=3000,
                               messages=request)
        raw = response.choices[0].message.content or ""
        d = json.loads(raw)
        return _result(d.get("emotion"), d.get("confidence", 0), d.get("body_summary"), d.get("words_summary"),
                       d.get("reason"), raw, request, EMOTION_MODEL, time.time() - start)
    except Exception as e:  # the chat must go on whatever happens here
        return _result(raw=raw, request=request, model=EMOTION_MODEL, latency=time.time() - start,
                       error=f"{type(e).__name__}: {e}")


_WORDS = {
    "Frustrated": r"still don.?t|doesn.?t make sense|ugh|annoy|again\?|read this|makes no sense|stuck|hate",
    "Anxious": r"worried|nervous|scared|panic|anxious|going to fail",
    "Under pressure": r"quick|hurry|no time|running out|minutes left|fast|just tell me",
    "Confused": r"confus|don.?t (get|understand)|what do you mean|lost|unclear|huh",
    "Tired": r"tired|sleepy|exhausted|yawn",
    "Bored": r"boring|bored|whatever|meh",
    "Interested": r"interesting|cool|wow|tell me more|curious|fascinating|love this",
}


def _fake_detect(packet, request):
    """Deterministic stand-in for test mode: a few plain rules over the z-scores and the latest message."""
    sig = packet.get("signals") or {}

    def z(name, sign=1):
        v = (sig.get(name) or {}).get("z")
        return None if v is None else sign * v

    arousal = [v for v in (z("heart_rate_bpm"), z("rmssd_ms", -1), z("ppg_amplitude", -1),
                           z("pulse_arrival_ms", -1), z("pupil_mm")) if v is not None]
    arousal = sum(arousal) / len(arousal) if arousal else None
    text = str(packet.get("latest_message", "")).lower()
    said = [e for e, pattern in _WORDS.items() if re.search(pattern, text)]
    tired_body = (z("eye_openness") or 0) < -1.5 and (z("blinks_per_min") or 0) > 1.5

    if "Frustrated" in said and (arousal is None or arousal > 1):
        guess = ("Frustrated", 0.8 if arousal and arousal > 1.5 else 0.6)
    elif said and said[0] in ("Anxious", "Under pressure") and (arousal or 0) > 1:
        guess = (said[0], 0.7)
    elif "Confused" in said:
        guess = ("Confused", 0.7 if (z("frown") or 0) > 1 else 0.6)
    elif "Tired" in said or tired_body:
        guess = ("Tired", 0.7)
    elif said:
        guess = (said[0], 0.6)
    elif arousal is not None and arousal > 1.5:
        guess = ("Under pressure", 0.55)
    elif arousal is not None and abs(arousal) < 1:
        guess = ("Calm", 0.6)
    else:
        guess = ("Neutral", 0.5)
    body = "no body data" if arousal is None else f"average arousal z {arousal:.1f}"
    words = f"words suggest {', '.join(said)}" if said else "no clear emotion words"
    answer = {"emotion": guess[0], "confidence": guess[1], "body_summary": body, "words_summary": words,
              "reason": "test mode: simple rules, no API call"}
    return _result(guess[0], guess[1], body, words, answer["reason"], json.dumps(answer), request, "test-mode")


# ---------------------------------------------------------------- one full step, logged
def run_emotion_step(session_id, phase_id, message_id, block, chat_started_at, history, previous_emotion,
                     condition, test_mode=False):
    """Builds the packet, detects the emotion and logs both the emotion step and the LLM call.
    Runs in both conditions (section 6.3 step 7); seen_by_chatbot is True only for the emotion-aware chatbot.
    Returns the detect_emotion result plus "packet"."""
    packet = build_packet(session_id, block, chat_started_at, history, previous_emotion)
    result = detect_emotion(packet, test_mode=test_mode)
    answer = {k: result[k] for k in ("emotion", "confidence", "body_summary", "words_summary", "reason")}
    db.add_emotion_step(session_id, phase_id, message_id, packet, answer, result["emotion"], result["confidence"],
                        result["emotion_used"], seen_by_chatbot=condition == "emotion", model=result["model"],
                        latency_s=result["latency_s"], error=result["error"])
    db.log_llm_call(session_id, phase_id, kind="emotion", model=result["model"], request=result["request"],
                    response_text=result["raw"], latency_s=result["latency_s"], error=result["error"],
                    message_id=message_id,
                    meta={"emotion_used": result["emotion_used"], "condition": condition, "test_mode": test_mode})
    return {**result, "packet": packet}
