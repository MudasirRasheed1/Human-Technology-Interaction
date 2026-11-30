# Commands: start the sensors and the chatbot

Every command below runs in **PowerShell** (or the VS Code terminal) **inside this folder**:

```powershell
cd C:\Users\User\Desktop\VS_CODE\Sahi\emotion_chatbot
```

```powershell
conda activate torch
```

Run those two lines first in **every new terminal**. A study session uses **3 terminals**:

| Terminal | Runs | Keep it open? |
|---|---|---|
| 1 | sensor bridge (devices → database) | yes, the whole session |
| 2 | sensor check (is every signal arriving?) | only until all signals show OK |
| 3 | the chatbot (Streamlit) | yes, the whole session |

---

## A. One-time setup (first time on a computer)

1. Install the packages.

   ```powershell
   pip install -r requirements.txt
   ```

2. On the lab computer with the real devices, also install the sensor packages.

   ```powershell
   pip install -r requirements-sensors.txt
   ```

3. Check that `.env` exists and has your key (`OPENAI_API_KEY=...`). Optionally add `ADMIN_PASSWORD=...` to lock the admin page.

4. Create your sensor config from the example.

   ```powershell
   Copy-Item sensors_config.example.json sensors_config.json
   ```

5. Turn on the devices (ECG strap, PPG, eye tracker) and their LSL apps, then list the streams they publish.

   ```powershell
   python -c "import pylsl; [print(s.name(), '|', s.type(), '|', s.channel_count(), 'ch |', s.nominal_srate(), 'Hz') for s in pylsl.resolve_streams()]"
   ```

6. Open `sensors_config.json` and change each `"name"` and `"channel"` to match that list. Delete the blocks for devices you don't have.

7. Test the mapping without saving anything. The values should look sensible, for example a heart rate of about 60–100.

   ```powershell
   python sensor_bridge.py --source lsl,webcam --config sensors_config.json --dry-run
   ```

   Press `Ctrl+C` to stop.

---

### Movesense / Bluetooth chest strap (one-time check)

Put the strap on (wet the electrodes a little; it only wakes up on skin), and unpair it from any watch or phone app. Then:

```powershell
python sensor_bridge.py --ble-scan
```

Your strap shows with **HEART RATE** in front, e.g. `Movesense 2245...`. Test it without saving anything:

```powershell
python sensor_bridge.py --source ble --ble-name Movesense --dry-run
```

Within about 30 s you should see `hr 70  rmssd 40  pnn50 20` (numbers will differ). Press `Ctrl+C`.

---

### MAXREFDES280 PPG band (Analog Devices / Maxim)

The band only streams through Analog's own program, so the bridge reads the file that program writes.

1. Once per computer: install **MAXREFDES280 Reference Design Software** and the **Visual C++ 2013 Redistributable (x86)** (`vcredist_x86.exe` from Microsoft); without it, Start crashes with "Unable to load DLL 'PSnrACDC.dll'".
2. Each session: open the GUI, connect to the band, **Logging → File Log** (choose the folder, e.g. `Desktop\ICE_Project`), then **Start**.
3. Test that the bridge reads it:

```powershell
python sensor_bridge.py --source maxim --maxim-folder "$env:USERPROFILE\Desktop\ICE_Project" --dry-run
```

You should see `hr` (pulse rate) and `ppg` (pulse amplitude) values within about 30 s. Do not use **Flash Log** in the GUI.

---

### Gazepoint GP3 eye tracker (table-mounted, USB)

1. Once per computer: install **Gazepoint Control** (it also installs the camera driver; before that Windows shows "USB 2.0 Digital Imaging Camera" with error code 28).
2. Each session: open **Gazepoint Control**, check both eyes are found, and run its **calibration** (9 points is best). Keep it open; it owns the camera.
3. Test that the bridge reads it (look at the screen):

```powershell
python sensor_bridge.py --source gazepoint --dry-run
```

You should see `pupil` (mm), `fix` (fixation ms) and `blink` (per minute). Eye values only count while the person looks at the screen, so they stay empty if the tracker is not calibrated or the person looks away; a blink rate needs at least 10 s of on-screen looking in each 30-s window.

---

## B. Every session

### Step 1: Terminal 1, start the sensors

Put the sensors on the participant and turn on the devices. Then start the bridge with the devices you have.

**Movesense chest strap only** (heart rate and heart-rate variability):

```powershell
python sensor_bridge.py --source ble --ble-name Movesense
```

**Movesense strap + MAXREFDES280 PPG band** (the GUI must be streaming with File Log on):

```powershell
python sensor_bridge.py --source ble,maxim --ble-name Movesense --maxim-folder "$env:USERPROFILE\Desktop\ICE_Project"
```

**MAXREFDES280 PPG band + Gazepoint eye tracker** (both programs open, PPG GUI streaming with File Log on):

```powershell
python sensor_bridge.py --source maxim,gazepoint --maxim-folder "$env:USERPROFILE\Desktop\ICE_Project"
```

**Everything: Movesense ECG strap + PPG band + eye tracker + webcam:**

```powershell
python sensor_bridge.py --source ble,maxim,gazepoint,webcam --ble-name Movesense --maxim-folder "$env:USERPROFILE\Desktop\ICE_Project"
```

**Movesense strap + webcam:**

```powershell
python sensor_bridge.py --source ble,webcam --ble-name Movesense
```

**Movesense strap + LSL devices (PPG, eye tracker) + webcam**, the full setup:

```powershell
python sensor_bridge.py --source ble,lsl,webcam --ble-name Movesense --config sensors_config.json
```

The first source named wins when two give the same signal, so heart rate comes from the strap. The line `Bluetooth strap: connected to Movesense ...` must appear; if the strap drops out, the bridge reconnects by itself.

A short line prints every 10 s. Leave this terminal running until the session is over.

To see the webcam landmarks once while positioning the camera (nothing is saved), add `--preview`:

```powershell
python sensor_bridge.py --source lsl,webcam --config sensors_config.json --preview
```

No eye tracker or webcam today? Use only what you have:

```powershell
python sensor_bridge.py --source lsl --config sensors_config.json
```

```powershell
python sensor_bridge.py --source webcam
```

### Step 2: Terminal 2, check every signal is coming in

```powershell
python sensor_bridge.py --check
```

The live table should show **OK** for all 13 signals:

- `LOW QUALITY` means move the sensor, or keep the PPG hand still.
- `STALE` or `MISSING` means that device or stream is not arriving. Check its app and `sensors_config.json`.

Press `Ctrl+C` once everything is OK. The same table also appears on the study screen at the "Sensors" step.

### Step 3: Terminal 3, start the chatbot

```powershell
streamlit run app.py
```

The browser opens by itself. Then:

| Open | Address | Where |
|---|---|---|
| Participant screen | http://localhost:8501/study | participant's monitor, full screen (F11) |
| Admin dashboard | http://localhost:8501/admin | your screen, in a second window |
| Lab chatbot (old version) | http://localhost:8501/lab | only if you need it |

On the study screen, type the participant ID (P01–P32, pilots `PILOT1`…), leave **Test mode off**, and press **Start session**. Run the session from the admin dashboard.

If the browser is reloaded by mistake, enter the same ID and press **Resume session**.

### Step 4: After the session

1. Press `Ctrl+C` in Terminal 3 (chatbot) and Terminal 1 (sensors).
2. Everything is saved in `data/study.db`.
3. To back it up, use **Export all tables to CSV** in the admin dashboard (Data tab).

---

## C. Trying it without devices (practice / demo)

Simulated sensors instead of real devices, in Terminal 1:

```powershell
python sensor_bridge.py --source simulator --profile ramp
```

Profiles: `calm`, `stress`, `bored`, `tired`, `ramp` (calm for 5 min, then stress builds), `interactive`.

Replaying a real K-EmoCon recording (heart and PPG only):

```powershell
python sensor_bridge.py --source kemocon --pid 1
```

Chatbot with short timers and a separate test database, so the real data stays clean (Terminal 3):

```powershell
$env:STUDY_FAST = "4"; $env:STUDY_DB = "data/test.db"; streamlit run app.py
```

Then turn **Test mode on** on the setup screen to make no API calls. Close that terminal afterwards, or clear the settings, before a real session:

```powershell
Remove-Item Env:STUDY_FAST, Env:STUDY_DB
```

---

## D. After the whole study: analysis

```powershell
python analysis.py summary
```

```powershell
python analysis.py words-only
```

`summary` prints the results and writes CSVs to `data/analysis/`. `words-only` reruns the emotion step without sensor data (it uses the API). Add `--test` to try it free:

```powershell
python analysis.py words-only --test
```

---

## E. Problems

| Problem | Fix |
|---|---|
| `conda` is not recognized | open the **Anaconda Prompt**, or run `conda init powershell` once and reopen the terminal |
| `No heart-rate strap found` / `searching for a strap named 'Movesense'` | wear the strap with wet electrodes, unpair it from watches and phone apps (it allows one connection), turn Bluetooth on, scan again |
| PPG GUI says `Unable to load DLL 'PSnrACDC.dll'` when you press Start | install the Visual C++ 2013 Redistributable **x86** (`vcredist_x86.exe`) from Microsoft, then restart the GUI |
| bridge shows no `ppg` values with `--source maxim` | in the GUI, File Log must be on and streaming started; `--maxim-folder` must be the folder File Log writes to |
| `Gazepoint: cannot reach Gazepoint Control at 127.0.0.1:4242` | open Gazepoint Control (the bridge keeps retrying and reconnects by itself) |
| eye values stay `-` with `--source gazepoint` | calibrate in Gazepoint Control, sit 50–70 cm from the tracker, and look at the screen; check both eyes show in its window |
| `No module named bleak` | `pip install -r requirements-sensors.txt` (or `pip install bleak`) |
| `No module named pylsl` / `mediapipe` | `pip install -r requirements-sensors.txt` |
| webcam: `mediapipe has no attribute solutions` | `pip install mediapipe==0.10.21` |
| a stream is `MISSING` in `--check` | its LSL app is not running, or its `name` in `sensors_config.json` is wrong; list streams again (step A5) |
| page says "Port 8501 is in use" | a chatbot is already running; close the other terminal, or run `streamlit run app.py --server.port 8502` |
| admin dashboard asks for a password | it is `ADMIN_PASSWORD` in `.env` |
| replies show "[test reply]" | Test mode is on; turn it off on the setup screen (needs `OPENAI_API_KEY` in `.env`) |

More detail: [USER_MANUAL.md](USER_MANUAL.md).
