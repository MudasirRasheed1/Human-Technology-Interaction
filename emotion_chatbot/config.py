"""Paths and settings shared by training and the app. Secrets (the OpenAI key) live in .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR / ".env")

KEMOCON_ROOT = Path(os.environ.get("KEMOCON_ROOT") or APP_DIR.parent / "K EmoCon")
MODEL_PATH = APP_DIR / "models" / "va_model.joblib"
LOG_DIR = APP_DIR / "logs"

OPENAI_MODEL = os.environ.get("OPENAI_MODEL") or "gpt-4o-mini"
OPENAI_TEMPERATURE = os.environ.get("OPENAI_TEMPERATURE")   # unset = the model's default
# Reasoning models only: "low" keeps replies quick for a live chat; ignored by models without reasoning.
OPENAI_REASONING_EFFORT = os.environ.get("OPENAI_REASONING_EFFORT") or "low"

TEXT_AFFECT_MODEL = os.environ.get("TEXT_AFFECT_MODEL") or OPENAI_MODEL   # rates each message's tone

WINDOW_SEC = 10       # each estimate uses the last 10 s of signal
STEP_SEC = 5          # a new estimate every 5 s (K-EmoCon's annotation rate)
BASELINE_SEC = 120    # the first 2 minutes of a session are the person's baseline
SMOOTH_SEC = 30       # readings sent to the LLM are averaged over the last 30 s

# Combining sensors with the tone of the user's messages
TEXT_WEIGHT = {"valence": 0.8, "arousal": 0.5}  # share taken from the message at full confidence
TEXT_DECAY = 0.6        # per message, how much of an old message estimate's confidence is kept
DISAGREE = 1.5          # gap (1-5 scale) between message and sensors worth telling the LLM about
STRESS_TURNS = 2        # consecutive stressed messages before a short pause may be suggested
BREAK_GAP_SEC = 600     # ... and at most once every 10 minutes

# ---------------------------------------------------------------- study mode (study plan, Nov 2026)
# Everything the study screens, the sensor bridge and the emotion step share. See USER_MANUAL.md.
DB_PATH = Path(os.environ.get("STUDY_DB") or APP_DIR / "data" / "study.db")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "")      # empty = admin dashboard open (lab computer only)
EMOTION_MODEL = os.environ.get("EMOTION_MODEL") or OPENAI_MODEL   # LLM call 1 (emotion step)

# Signals in the order the emotion-step prompt explains them (section 6.4 of the study plan)
# Nov 24: only what our three devices give reliably. Movesense ECG -> heart rate, RMSSD, pNN50;
# MAXREFDES280 PPG band -> pulse amplitude; Gazepoint GP3 -> pupil, fixation length, blink rate.
# Dropped: the webcam (not used) and pulse arrival time (needs ECG and PPG clocks in sync to a few ms).
STUDY_SIGNALS = ["heart_rate_bpm", "rmssd_ms", "pnn50_pct", "ppg_amplitude",
                 "pupil_mm", "fixation_ms", "blinks_per_min"]
SENSOR_STEP_SEC = 10        # a new value for every signal every 10 s ...
SENSOR_WINDOW_SEC = 30      # ... computed over the last 30 s
HRV_WINDOW_SEC = 60         # ... or 60 s for heart-rate variability (rmssd_ms, pnn50_pct)
QUALITY_MIN = 0.6           # below this a window is unreliable (told to the LLM, and shown in the admin view)
SENSOR_STALE_SEC = 30       # no new window for this long = the signal is not coming in
CONFIDENCE_MIN = 0.5        # emotion confidence below this counts as Unknown
EMOTION_HISTORY = 6         # recent messages sent with each data packet

# Session timing in seconds (section 2 of the study plan)
BASELINE_REST_SEC = 60      # calm baseline: sit quietly (was 2 min)
BASELINE_CHAT_SEC = 180     # ... then easy warm-up chat
REST_SEC = 60               # rest between the chats (was 3 min)
REST_CHAT_SEC = 120         # ... then warm-up chat again (new baseline)
CHAT_SEC = 480              # each learning chat
QUIZ_SEC = 240              # each quiz
PAUSE_AFTER_SEC = 120       # Frustrated/Anxious must last this long before a pause may be offered
PAUSE_GAP_SEC = 300         # ... and at most one pause offer every 5 minutes
