"""
Sensor bridge: run this in its own terminal next to the Streamlit app. Every 10 s it computes one value
per signal (over the last 30 s, 60 s for heart-rate variability) and writes it to the study database.
It does not need to know which participant or session is running; the app reads the values by time.

    python sensor_bridge.py --source simulator --profile stress      # no devices: simulated values
    python sensor_bridge.py --source kemocon --pid 1 --speed 1       # replay a K-EmoCon recording
    python sensor_bridge.py --source lsl --config sensors_config.json
    python sensor_bridge.py --source webcam                          # add --preview to see the landmarks
    python sensor_bridge.py --source lsl,webcam --config sensors_config.json
    python sensor_bridge.py --ble-scan                               # list Bluetooth chest straps nearby
    python sensor_bridge.py --source ble --ble-name Movesense        # Bluetooth heart-rate strap
    python sensor_bridge.py --source maxim --maxim-folder <folder>   # MAXREFDES280 PPG band (via its GUI log)
    python sensor_bridge.py --source gazepoint                       # Gazepoint GP3 eye tracker (Gazepoint Control open)
    python sensor_bridge.py --check                                  # is every signal coming in?

Every raw device reading is also saved, once a second, to the raw_samples table.
Add --dry-run to print the rows instead of writing them. Stop with Ctrl+C.
"""
import argparse
import json
import math
import os
import sys
import time
from datetime import datetime

import db
from config import QUALITY_MIN, SENSOR_STALE_SEC, SENSOR_STEP_SEC, STUDY_SIGNALS
from sensor_hub.window import WindowComputer

SHORT = {"heart_rate_bpm": "hr", "rmssd_ms": "rmssd", "pnn50_pct": "pnn50", "ppg_amplitude": "ppg",
         "pulse_arrival_ms": "pat", "pupil_mm": "pupil", "fixation_ms": "fix", "blinks_per_min": "blink",
         "frown": "frown", "smile": "smile", "eye_openness": "eye", "lean_in": "lean", "movement": "move"}


def make_sources(args):
    """The sources named in --source, in that order (the first one wins when two give the same signal)."""
    sources = []
    for name in args.source.split(","):
        name = name.strip()
        if name == "simulator":
            from sensor_hub.sources.simulator import SimulatorSource
            sources.append(SimulatorSource(args.profile, delay=args.delay))
        elif name == "kemocon":
            from sensor_hub.sources.kemocon_replay import KEmoConReplaySource
            sources.append(KEmoConReplaySource(args.pid, speed=args.speed, start_s=args.start))
        elif name == "lsl":
            from sensor_hub.sources.lsl_source import LSLSource
            with open(args.config, encoding="utf-8") as f:
                sources.append(LSLSource(json.load(f)))
        elif name == "webcam":
            from sensor_hub.sources.webcam_source import WebcamSource
            sources.append(WebcamSource(args.camera, show_preview=args.preview))
        elif name == "ble":
            from sensor_hub.sources.ble_hr_source import BLEHeartRateSource
            sources.append(BLEHeartRateSource(address=args.ble_address, name_contains=args.ble_name))
        elif name == "maxim":
            from sensor_hub.sources.maxim_ppg_source import MaximPPGFileSource
            sources.append(MaximPPGFileSource(args.maxim_folder, channel=args.maxim_channel))
        elif name == "gazepoint":
            from sensor_hub.sources.gazepoint_source import GazepointSource
            sources.append(GazepointSource(args.gaze_host, args.gaze_port))
        else:
            sys.exit(f"Unknown source {name!r}: use simulator, kemocon, lsl, webcam, ble, maxim or gazepoint")
    return sources


def compact(t, rows):
    """One short line per window: each value, with ? for low quality and - for no value."""
    parts = []
    for r in rows:
        v = "-" if r["value"] is None else f"{r['value']:.3g}" + ("?" if r["quality"] < QUALITY_MIN else "")
        parts.append(f"{SHORT[r['signal']]} {v}")
    return f"{datetime.fromtimestamp(t):%H:%M:%S}  " + "  ".join(parts)


def run(args):
    sources = make_sources(args)
    if not args.dry_run:
        db.init_db()
    for s in sources:
        s.start()
    wc = WindowComputer(sources)
    step = args.step
    t_next = math.ceil(time.time() / step) * step            # windows end on round times (…:00, :10, :20)
    print(f"Sources: {', '.join(s.name for s in sources)}. A row per signal every {step:g} s "
          f"{'(dry run, not written)' if args.dry_run else 'to ' + str(db.DB_PATH)}. Ctrl+C stops.")
    t_raw = time.time() + 1
    try:
        while True:
            wc.collect()
            if time.time() >= t_raw:                            # every raw reading, saved once a second
                raw = wc.take_raw()
                if not args.dry_run:
                    try:
                        db.insert_raw_samples(raw)
                    except Exception as e:
                        print(f"[raw] could not save {len(raw)} samples: {e}")
                t_raw = time.time() + 1
            if time.time() < t_next:
                time.sleep(0.2)
                continue
            rows = wc.compute(t_next)
            if args.dry_run:
                for r in rows:
                    print(f"  {r['signal']:<17} {str(r['value']):>9}  q {r['quality']:.2f}  {r['source']}")
            else:
                db.insert_sensor_windows(rows)
            print(compact(t_next, rows), flush=True)
            t_next += step
            while t_next < time.time() - step:                 # fell behind (e.g. laptop slept): skip ahead
                t_next += step
    except KeyboardInterrupt:
        print("Stopping ...")
    finally:
        for s in sources:
            try:
                s.stop()
            except Exception as e:
                print(f"[{s.name}] error while stopping: {e}")
    print("Stopped.")


def status(row, now):
    """OK, LOW QUALITY, NO VALUE, STALE or MISSING for one signal's latest window."""
    if row is None:
        return "MISSING"
    if now - row["t"] > SENSOR_STALE_SEC:
        return "STALE"
    if row["value"] is None or row["value"] != row["value"]:     # None or NaN
        return "NO VALUE"
    return "LOW QUALITY" if row["quality"] < QUALITY_MIN else "OK"


def check(args):
    """Live table of every signal's latest window, refreshed every 2 s (--once prints it once)."""
    db.init_db()
    clear = sys.stdout.isatty() and not args.once
    if clear and os.name == "nt":
        os.system("")                                         # lets the Windows console understand ANSI codes
    try:
        while True:
            now = time.time()
            latest = {r["signal"]: r for r in db.latest_sensor_windows().to_dict("records")}
            lines = [f"Signals in {db.DB_PATH}  ({datetime.fromtimestamp(now):%H:%M:%S})", "",
                     f"{'signal':<17} {'value':>9} {'quality':>7} {'age s':>7}  {'source':<18} status",
                     "-" * 72]
            n_ok = 0
            for sig in STUDY_SIGNALS:
                r = latest.get(sig)
                st = status(r, now)
                n_ok += st == "OK"
                if r is None:
                    lines.append(f"{sig:<17} {'':>9} {'':>7} {'':>7}  {'':<18} {st}")
                else:
                    value = "-" if st == "NO VALUE" else f"{r['value']:.4g}"
                    lines.append(f"{sig:<17} {value:>9} {r['quality']:>7.2f} {now - r['t']:>7.0f}  "
                                 f"{str(r['source'])[:18]:<18} {st}")
            lines += ["", f"{n_ok}/{len(STUDY_SIGNALS)} signals OK (STALE = nothing new for {SENSOR_STALE_SEC} s, "
                      f"LOW QUALITY = under {QUALITY_MIN})"]
            print(("\033[2J\033[H" if clear else "") + "\n".join(lines), flush=True)
            if args.once:
                return
            time.sleep(2)
    except KeyboardInterrupt:
        pass


def main():
    ap = argparse.ArgumentParser(description="Sensor bridge: writes one value per signal every 10 s "
                                             "to the study database.")
    ap.add_argument("--source", default="simulator", help="simulator, kemocon, lsl, webcam, ble, maxim, gazepoint, or several "
                                                          "joined by commas (e.g. ble,lsl,webcam)")
    ap.add_argument("--profile", default="calm",
                    help="simulator: calm, stress, bored, tired, ramp or interactive (reads data/sim_state.json)")
    ap.add_argument("--delay", type=float, default=60, help="simulator: seconds before stress/bored/tired begins")
    ap.add_argument("--pid", type=int, default=1, help="kemocon: participant number")
    ap.add_argument("--speed", type=float, default=1.0, help="kemocon: replay speed (1 = real time)")
    ap.add_argument("--start", type=float, default=0, help="kemocon: start at this second of the recording")
    ap.add_argument("--config", default="sensors_config.json", help="lsl: stream mapping file")
    ap.add_argument("--camera", type=int, default=0, help="webcam: camera number")
    ap.add_argument("--preview", action="store_true", help="webcam: show a local preview window (never saved)")
    ap.add_argument("--gaze-host", default="127.0.0.1", help="gazepoint: computer running Gazepoint Control")
    ap.add_argument("--gaze-port", type=int, default=4242, help="gazepoint: Open Gaze API port")
    ap.add_argument("--maxim-folder", default=os.path.expanduser(r"~\Desktop\ICE_Project"),
                    help="maxim: the folder the MAXREFDES280 GUI logs to (Logging -> File Log)")
    ap.add_argument("--maxim-channel", default="sum", choices=["sum", "pd1", "pd2"],
                    help="maxim: which photodiode to use (sum = PD1 + PD2)")
    ap.add_argument("--ble-name", help="ble: connect to the first strap whose name contains this (e.g. Movesense)")
    ap.add_argument("--ble-address", help="ble: connect to the strap with this address (see --ble-scan)")
    ap.add_argument("--ble-scan", action="store_true", help="list nearby Bluetooth devices and exit")
    ap.add_argument("--check", action="store_true", help="show whether every signal is coming in, then exit "
                                                         "with Ctrl+C")
    ap.add_argument("--dry-run", action="store_true", help="print the rows instead of writing them")
    ap.add_argument("--step", type=float, default=SENSOR_STEP_SEC, help=argparse.SUPPRESS)   # fast testing
    ap.add_argument("--once", action="store_true", help=argparse.SUPPRESS)                  # --check, one table
    args = ap.parse_args()
    if args.ble_scan:
        from sensor_hub.sources.ble_hr_source import scan
        print("Scanning for 8 s (wear the strap so it wakes up)...")
        rows = scan()
        shown = [r for r in rows if r[3] or r[0] != "(no name)"]
        for name, address, rssi, is_hr in shown:
            print(f"{'HEART RATE  ' if is_hr else '            '}{name:30} {address:20} signal {rssi}")
        if not any(r[3] for r in rows):
            print("No heart-rate strap found. Wear it (wet the electrodes), unpair it from watches and phones, "
                  "and scan again.")
        print(f"({len(rows) - len(shown)} unnamed devices hidden)")
        return
    if args.check:
        check(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
