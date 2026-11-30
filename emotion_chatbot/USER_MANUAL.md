# User manual: emotion-aware chatbot study

Just need the commands? See **[COMMANDS.md](COMMANDS.md)**.

This app runs the study described in *Emotion-Aware Chatbot: Study Plan and Rule-Based Emotion Mapping*
(Nov 2026). It covers one 80-minute session per participant, on one screen:

> Form 1 → sensors check → calm baseline → **Chatbot 1** (8 min) → **Quiz 1** → **Form 2** → rest →
> **Chatbot 2** (8 min) → **Quiz 2** → **Form 3** → **Form 4** → debrief

The researcher follows and controls the session from an **admin dashboard** in a second tab or on a
second screen. Everything is stored in one SQLite database, `data/study.db`.

---

## 1. Install (once per computer)

You need Python 3.10 and the files in this folder.

```bash
conda create -n torch python=3.10
```

```bash
conda activate torch
```

```bash
pip install -r requirements.txt
```

On the lab computer with the real devices, also install the sensor extras:

```bash
pip install -r requirements-sensors.txt
```

Then create a file named `.env` in this folder:

```
OPENAI_API_KEY=sk-...           # your key; never share or commit this file
OPENAI_MODEL=gpt-4o-mini        # the model that writes replies (LLM call 2)
EMOTION_MODEL=                  # optional: model for the emotion step (LLM call 1); empty = OPENAI_MODEL
OPENAI_REASONING_EFFORT=low     # reasoning models only
OPENAI_TEMPERATURE=             # optional fixed temperature for replies
ADMIN_PASSWORD=                 # optional: password for the admin dashboard
```

Without a key the app still runs in **test mode**: no API calls, and the replies show what the model
would have received.

## 2. Start a session (every participant)

Open **two terminals** in this folder (`conda activate torch` in each).

**Terminal 1, sensors:** start the sensor bridge (section 4 explains the options).

```bash
python sensor_bridge.py --source lsl,webcam --config sensors_config.json
```

**Terminal 2, the app:**

```bash
streamlit run app.py
```

The browser opens at `http://localhost:8501`.

| Address | What it is | Who sees it |
|---|---|---|
| `http://localhost:8501/study` | the participant screen (the default page) | participant |
| `http://localhost:8501/admin` | the admin dashboard | researcher only (second tab or screen) |
| `http://localhost:8501/lab` | the earlier lab chatbot (K-EmoCon replay, affect monitor, demo scenarios) | researcher |

Put the study page full-screen on the participant's monitor (F11). Open the admin page on your own
screen. Keep both windows visible, because browsers slow down pages in hidden tabs.

### On the study screen (before the participant sits down)
1. Type the **Participant ID** (`P01`–`P32`; `1` or `p1` also work). The screen shows the **group**
   (G1–G4) and which chatbot and topic come first. Groups rotate P01→G1, P02→G2, P03→G3, P04→G4, P05→G1, and so on.
   Any ID that is not P01–P99 (for example `PILOT1`) is marked as a **pilot**, and the analysis leaves it out.
2. Leave **Test mode** off for real sessions. It is on by default only when no API key is found.
3. Press **Start session**. If the browser is reloaded by accident, enter the same ID and press
   **Resume session**. The session carries on at the step it was on, and its timers keep running.

### What happens next (section 2 of the study plan)

| Step | Screen | Time | Moves on |
|---|---|---|---|
| Welcome | welcome text, consent box, **Form 1** | ~7 min | participant presses Continue |
| Sensors | live table: is every signal coming in? | ~7 min | Continue (warns about missing signals) |
| Calm baseline | "just sit and look at the screen" | 2 min | automatically |
| Warm-up chat | light chat ("Hi! How do you like to spend a free weekend?") | 3 min | automatically; **baseline 1 is saved** |
| Before chat 1 | the "before each chat" text | — | participant presses Start |
| **Chatbot 1** | chat window, countdown, learning-goals box | 8 min | automatically when time is up |
| **Quiz 1** | 10 questions with a countdown | 4 min | Submit, or automatically at 0:00 |
| **Form 2** | Parts A–E (Part E = a few of their own messages) | ~8 min | Continue |
| Rest | quiet screen | 3 min | automatically |
| Warm-up chat | light chat again | 2 min | automatically; **baseline 2 is saved** |
| Chatbot 2, Quiz 2, Form 3 | as above | | ("take the sensors off" hint after quiz 2) |
| **Form 4** | comparison, then "the researcher will ask a few questions" | ~3 min | Continue |
| Debrief | the debrief text | | session marked finished |

Participants only ever see "Chatbot 1" and "Chatbot 2". The condition, the detected emotions and the
quiz score are never shown to them. The texts from section 3.1 (what you say) are on screen at each
step, and the admin dashboard shows the one to read aloud.

## 3. The admin dashboard (`/admin`)

Pick the session at the top. Auto-refresh updates the page every 2 s.

- **Live**: participant, group, pilot or excluded flags, current step and time left, the plan (which
  chat is normal and which is emotion-aware), the **script to read now**, the timetable, and the session controls:
  **Next step**, **Back one step** and **End session**. The study screen reacts within about a second. Next saves
  whatever was filled in on a form or quiz, marked incomplete. Also here: a **notes** box (the plan says to note when
  someone goes quiet), live **sensor status**, the **baselines**, and a z-score chart.
- **Conversation**: the main inspector. For every participant message you see:
  1. **Emotion packet**: the exact data sent to LLM call 1 (all signals with now, baseline mean and SD, z,
     trend_z and quality; the last 6 messages; the previous emotion).
  2. **Emotion answer**: the raw JSON that came back, plus the emotion, confidence, the emotion used (Unknown
     if confidence < 0.5), and whether the chatbot saw it (only in the emotion-aware chat).
  3. **Reply prompt** and **Messages sent**: exactly what LLM call 2 received.
  4. **Reply**: the answer, its latency, and whether a pause was allowed.
- **LLM calls**: every call to OpenAI (warm-up, emotion, reply, words-only reruns, lab), with the full request and response.
- **Results**: quiz scores, all forms, Part E answers.
- **Data**: **Export all tables to CSV** (zip download), and **delete a participant's data** (type the ID to
  confirm). Use this when someone asks for their data to be deleted.

Anyone with prior knowledge 4 or 5 in Form 1 (Q9 or Q10) is flagged **excluded** automatically. They are
not told, and they can finish the session normally.

## 4. Sensors: connecting real devices

The **sensor bridge** (`sensor_bridge.py`) is a separate program. Every 10 s it computes all 13 values
(30-s windows, 60-s for heart-rate variability) and their quality, and writes them to the database. The app
reads them by time, so the bridge does not need to know who the participant is. Start it before the
session and leave it running.

| Command | Use it for |
|---|---|
| `python sensor_bridge.py --source simulator --profile calm` | trying the app without devices (profiles: `calm`, `stress`, `bored`, `tired`, `ramp`, `interactive`) |
| `python sensor_bridge.py --source kemocon --pid 1` | replaying a K-EmoCon recording (heart and PPG only) |
| `python sensor_bridge.py --ble-scan` | list Bluetooth chest straps nearby (wear the strap first) |
| `python sensor_bridge.py --source ble --ble-name Movesense` | Bluetooth chest strap (Movesense, Suunto, Polar, Garmin): heart rate, RMSSD, pNN50 from its RR intervals |
| `python sensor_bridge.py --source maxim --maxim-folder <GUI log folder>` | MAXREFDES280 PPG band: reads the binary log its GUI writes while streaming (Logging → File Log); gives pulse amplitude, pulse rate and movement |
| `python sensor_bridge.py --source gazepoint` | Gazepoint GP3 eye tracker via Gazepoint Control's Open Gaze API (port 4242): pupil size in mm, fixation length, blinks, and whether the person looks at the screen (needs calibration) |
| `python sensor_bridge.py --source lsl --config sensors_config.json` | ECG strap, PPG and eye tracker over Lab Streaming Layer |
| `python sensor_bridge.py --source webcam` | face and posture from the webcam (MediaPipe; video is never saved) |
| `python sensor_bridge.py --source ble,lsl,webcam --ble-name Movesense --config sensors_config.json` | the real study setup |
| `python sensor_bridge.py --check` | live table: OK / LOW QUALITY / STALE / MISSING for every signal |
| add `--dry-run` | print the values instead of saving them |

The `interactive` simulator profile reads `data/sim_state.json`. Write `{"profile": "stress"}` into it to
switch the profile while it runs.

### Set up LSL devices (ECG strap, PPG, eye tracker)
Most lab devices can publish their data as LSL streams: Polar H10 through a relay app, Pupil Labs or Tobii
through their LSL plugins, and Shimmer or BITalino for PPG.

1. Start the devices and their LSL apps, then list the streams:

   ```bash
   python -c "import pylsl; [print(s.name(), '|', s.type(), '|', s.channel_count()) for s in pylsl.resolve_streams()]"
   ```

2. Copy `sensors_config.example.json` to `sensors_config.json`. Change `name` and `channel` for each stream to
   what you saw, and delete the streams you don't have. The file explains every field.
3. Run `python sensor_bridge.py --source lsl --config sensors_config.json --dry-run` and check the values are
   sensible. Then run it without `--dry-run`.

### Add a device that is not on LSL
Write a small class in `sensor_hub/sources/`. It only has to return the device's raw samples. The cleaning,
windowing, baseline and quality calculations are shared:

```python
from sensor_hub.base import SensorSource, Sample

class MyChestStrap(SensorSource):
    name = "mystrap"
    signals = ["heart_rate_bpm", "rmssd_ms", "pnn50_pct"]

    def start(self):
        self.dev = mysdk.connect()

    def poll(self):                       # new samples since the last call
        return [Sample("rr_ms", t, rr) for t, rr in self.dev.read_new_rr()]
```

If the device already gives finished values (for example heart rate), override
`window_values(t_end)` instead and return `{"heart_rate_bpm": (value, quality)}`. The raw stream names
the hub understands (ecg, rr_ms, hr, ppg, acc, pupil, gaze, gaze_on_screen, blink, fixation, and the
webcam values) are listed in `sensor_hub/base.py`. Register the new source in `sensor_bridge.py`, next to the others.

### Practical rules (section 6.1)
- Eye data is only used while the person looks at the screen (`gaze_on_screen`, or gaze inside 0–1).
- Keep the PPG hand still. Big movement from the accelerometer marks the PPG data as noisy.
- Webcam frames are processed live and thrown away. Only numbers are kept, and only numbers and chat
  text go to OpenAI.
- Same room, lights, screen brightness and chair for everyone, because pupil size changes with light.

## 5. How the emotion-aware chatbot works (section 6)

At every participant message, in **both** chats:
1. A **data packet** is built: every signal's current value, the person's baseline mean and SD, z-score,
   last 3 z-scores and quality, plus the last 6 messages, the new message and the previous emotion.
2. **LLM call 1, the emotion step**, runs at temperature 0 with the study plan's prompt word for word. It answers
   in JSON with one of Frustrated, Anxious, Confused, Under pressure, Interested, Bored, Tired, Calm, Neutral,
   Unknown, plus a confidence and reasons. Confidence under 0.5 counts as Unknown. The result is logged in both chats.
3. **LLM call 2, the reply.** The normal chatbot gets only the tutor prompt (section 3.4). The emotion-aware chatbot
   also gets "Detected emotion: X (confidence c). Follow the reply rule for X. Never mention sensors.", the
   rule from table 6.7, and the two rules that apply to every reply. For Calm, Neutral or Unknown it gets the tutor
   prompt only, exactly like the normal chatbot.
4. **Pauses**: offered at most once every 5 minutes, only after Frustrated or Anxious has lasted about 2 minutes.
   Tired gets its "suggest a short break if it lasts" rule in the same way.

The emotion step adds a few seconds per reply; the participant sees a quiet "…" while it runs.

Settings (timers, thresholds, models) are in the "study mode" section of `config.py`. The study texts,
quizzes, forms and reply rules are in `study_content.py`, and the prompts are in `study_prompts.py` and
`emotion_step.py`.

## 6. After the study: analysis (section 7)

```bash
python analysis.py summary
```

This prints the results and writes CSVs to `data/analysis/`:
- quiz score, PETS total, frustration (NASA-TLX item), and the change in "calm or worked up" from Form 1, per
  participant and chatbot;
- **Wilcoxon signed-rank tests** (paired), normal vs emotion-aware;
- **label agreement**: the LLM's emotion vs the participant's Part E look-back word, message by message;
- how often each reply rule fired, and the average reply length per chatbot.

Pilots, and anyone with prior knowledge 4–5, are left out.

```bash
python analysis.py words-only
```

This reruns the emotion step on every logged packet **without the sensor data**, then compares agreement with
Part E for sensors + words vs words only (section 6.6, "show the sensors add something"). It makes API calls;
add `--test` to try it without any.

## 7. Trying it without devices or a key

```bash
python sensor_bridge.py --source simulator --profile ramp
```

```bash
streamlit run app.py
```

Turn on **Test mode** on the setup screen. To walk through a whole session quickly, set `STUDY_FAST=4`
before starting Streamlit (all timers divided by 4). In PowerShell:

```powershell
$env:STUDY_FAST = "4"; streamlit run app.py
```

Never use `STUDY_FAST` for a real session. To keep test data out of the real database, also set
`STUDY_DB` to another file, for example `$env:STUDY_DB = "data/test.db"`.

## 8. Before the first real participant (checklist from the study plan)
- [ ] Ethics approval in hand. Consent form mentions the webcam.
- [ ] All sensors show **OK** in `python sensor_bridge.py --check`.
- [ ] `assets/sam_valence.png` and `assets/sam_arousal.png` added (the Self-Assessment Manikin rows of 9
      figures; they appear above the mood questions automatically).
- [ ] Run 4 pilot participants (IDs like `PILOT1`), then check: do heart-rate and pupil z-scores go above 1 during
      the chats? Do both quizzes get similar scores (aim for 50–60%)? Does a pause fire at most about once per chat?
      Does the session fit in 80 minutes?
- [ ] Freeze the settings and prompts, then delete or move `data/study.db` (it contains the pilots) before P01.
- [ ] Screening question ("heart condition or heart-rate medicine?") asked at sign-up and **not stored**.

## 9. Sharing this project
Send the whole folder **without** `.env` (your API key), `data/` (participant data) and `logs/`. The other
person runs the install in section 1 and makes their own `.env`.

## 10. Files

| File | What it does |
|---|---|
| `app.py` | entry point, sends the browser to the study, admin or lab page |
| `views/study.py` | participant screens: forms, baseline, chats, quizzes, debrief |
| `views/admin.py` | researcher dashboard |
| `views/lab.py` | the earlier lab chatbot, unchanged |
| `study_control.py` | order of the steps, timers, remote controls from the dashboard |
| `study_content.py` | everything participants read: goals, quizzes, forms, PETS, scripts, reply rules |
| `study_prompts.py` | tutor prompt, warm-up prompt, reply rules in the prompt, pause timing |
| `emotion_step.py` | baseline, data packet, LLM call 1 |
| `part_e.py` | picks the messages shown in Part E |
| `analysis.py` | statistics after the study |
| `db.py` | the SQLite database (`data/study.db`) |
| `sensor_bridge.py`, `sensor_hub/` | sensor devices → values every 10 s → database |
| `config.py` | all settings |
| `affect_model.py`, `signals.py`, `text_affect.py`, `prompting.py`, `train_va_model.py`, `llm.py` | the earlier valence/arousal pipeline used by the lab page (unchanged; `llm.py` is shared) |
