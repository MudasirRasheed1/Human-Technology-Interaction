"""
Analysis after the study (section 7 of the study plan, plus the words-only check of section 6.6).

    python analysis.py summary              tables for the write-up; CSVs go to data/analysis/
    python analysis.py words-only           reruns the emotion step without body data, then compares with Part E
    python analysis.py words-only --test    the same without API calls (test-mode guesses)

Who is left out: pilots (any ID that is not P01-P99, or marked as pilot), anyone the researcher marked as excluded
in the admin view, and anyone with prior knowledge 4 or 5 (Form 1 Q9 immune system or Q10 blood sugar). Every
participant learns BOTH topics, so both questions are relevant: a 4 or 5 on EITHER one excludes the person.
Each participant's latest session with data is used.

Measures per participant and chatbot (normal / emotion-aware):
  quiz_score    correct answers out of 10
  pets_total    PETS mean of the 10 items, 0-100 (paper: subscale means weighted by item count = mean of all items)
  pets_er/ut    PETS subscales (Emotional Responsiveness E1-E6, Understanding and Trust U1-U4)
  frustration   Part B Q8 "How stressed, irritated or discouraged did you feel?" (0-100)
  tlx_raw       mean of the 6 NASA-TLX sliders (Q6 already runs 0 Perfect - 100 Failure)
  calm_change   Part A Q2 minus Form 1 Q12 ("calm or worked up", 1-9; positive = more worked up than at the start)
  happy_change  Part A Q1 minus Form 1 Q11 (1-9; positive = happier than at the start)
  fa_q9..fa_q14 Part D items (1-7)
Normal vs emotion-aware: Wilcoxon signed-rank test, paired by participant (scipy.stats.wilcoxon).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

import db
import study_content as sc
from config import APP_DIR

OUT_DIR = APP_DIR / "data" / "analysis"
MAIN = ["pets_total", "frustration", "calm_change"]          # report these first (section 7)
MEASURES = MAIN + ["quiz_score", "pets_er", "pets_ut", "tlx_raw", "happy_change"] + sc.FORM_AFTER_KEYS["part_d"]
AFTER_FORM = {1: "form2", 2: "form3"}


def _json(text):
    try:
        return json.loads(text) if isinstance(text, str) and text else {}
    except ValueError:
        return {}


def _num(answers, key):
    try:
        return float(answers[key])
    except (KeyError, TypeError, ValueError):
        return np.nan


def _mean(answers, keys):
    values = [_num(answers, k) for k in keys]
    return np.nan if any(np.isnan(values)) else float(np.mean(values))


def _show(title, df):
    print(f"\n=== {title} ===")
    print("(no data)" if df is None or df.empty else df.to_string(index=False))


# ---------------------------------------------------------------- loading
def participants():
    """One row per participant: pid, session_id, group, included, reason (why left out)."""
    sessions = db.frame("SELECT * FROM sessions ORDER BY started_at")
    if sessions.empty:
        return pd.DataFrame(columns=["pid", "session_id", "group", "included", "reason"])
    with_data = set(db.frame("SELECT session_id FROM form_responses UNION SELECT session_id FROM quiz_results")
                    ["session_id"])
    sessions["has_data"] = sessions["session_id"].isin(with_data)
    sessions = sessions.sort_values(["has_data", "started_at"]).groupby("pid").tail(1)
    marked = {r["pid"]: r for r in db.frame("SELECT * FROM participants").to_dict("records")}
    rows = []
    for s in sessions.to_dict("records"):
        pid, p = s["pid"], marked.get(s["pid"], {})
        form1 = _form(s["session_id"], "form1")
        reasons = []
        if sc.is_pilot(pid) or p.get("is_pilot"):
            reasons.append("pilot")
        if p.get("excluded_reason"):
            reasons.append(f"marked: {p['excluded_reason']}")
        knows = [_num(form1, sc.FORM1_KEYS["knows_A"]), _num(form1, sc.FORM1_KEYS["knows_B"])]
        if any(k >= 4 for k in knows if not np.isnan(k)):
            reasons.append("prior knowledge 4-5")
        if not form1:
            reasons.append("no Form 1 (prior knowledge unknown; kept)")
        group = s.get("group_name") or p.get("group_name") or sc.assign_group(pid)
        rows.append({"pid": pid, "session_id": s["session_id"], "group": group,
                     "included": not any(r for r in reasons if not r.endswith("kept)")),
                     "reason": "; ".join(reasons)})
    return pd.DataFrame(rows).sort_values("pid")


def _form(session_id, form):
    rows = db.frame("SELECT answers_json FROM form_responses WHERE session_id=? AND form=? ORDER BY id",
                    (session_id, form))
    return _json(rows["answers_json"].iloc[-1]) if len(rows) else {}


def scores(people):
    """One row per participant and chatbot with every measure."""
    rows = []
    for p in people.to_dict("records"):
        form1 = _form(p["session_id"], "form1")
        quiz = db.frame("SELECT block, score FROM quiz_results WHERE session_id=? ORDER BY id", (p["session_id"],))
        for plan in sc.chat_plan(p["group"]):
            a = _form(p["session_id"], AFTER_FORM[plan["block"]])
            q = quiz[quiz["block"] == plan["block"]]
            row = {"pid": p["pid"], "group": p["group"], "block": plan["block"], "condition": plan["condition"],
                   "topic": plan["topic"], "chatbot": plan["chatbot_label"],
                   "quiz_score": float(q["score"].iloc[-1]) if len(q) else np.nan,
                   "pets_total": _mean(a, sc.PETS_KEYS),
                   "pets_er": _mean(a, sc.PETS_KEYS[:6]), "pets_ut": _mean(a, sc.PETS_KEYS[6:]),
                   "frustration": _num(a, sc.FORM_AFTER_KEYS["frustration"]),
                   "tlx_raw": _mean(a, sc.FORM_AFTER_KEYS["tlx"]),
                   "calm_change": _num(a, sc.FORM_AFTER_KEYS["calm_worked_up"])
                   - _num(form1, sc.FORM1_KEYS["calm_worked_up"]),
                   "happy_change": _num(a, sc.FORM_AFTER_KEYS["happy"]) - _num(form1, sc.FORM1_KEYS["happy"])}
            row.update({k: _num(a, k) for k in sc.FORM_AFTER_KEYS["part_d"]})
            rows.append(row)
    return pd.DataFrame(rows)


def paired_tests(table):
    """Wilcoxon signed-rank, normal vs emotion-aware, for every measure (complete pairs only)."""
    rows = []
    for m in MEASURES:
        wide = table.pivot_table(index="pid", columns="condition", values=m).dropna()
        if not {"normal", "emotion"} <= set(wide.columns) or wide.empty:
            rows.append({"measure": m, "n": 0})
            continue
        try:
            if (wide["emotion"] == wide["normal"]).all():
                raise ValueError("every difference is zero")
            w, p = wilcoxon(wide["emotion"], wide["normal"])
        except ValueError:
            w, p = np.nan, np.nan
        rows.append({"measure": m, "n": len(wide), "median_normal": wide["normal"].median(),
                     "median_emotion": wide["emotion"].median(), "mean_normal": wide["normal"].mean(),
                     "mean_emotion": wide["emotion"].mean(), "W": w, "p": p})
    return pd.DataFrame(rows).round(3)


def _steps(words_only):
    steps = db.frame("SELECT e.*, p.block, p.condition FROM emotion_steps e LEFT JOIN phases p ON p.id = e.phase_id "
                     "WHERE e.words_only=? ORDER BY e.id", (int(words_only),))
    return steps.drop_duplicates("message_id", keep="last")


def labels(people):
    """Part E answers next to the detected emotion, message by message (both conditions)."""
    steps = _steps(False).set_index("message_id")
    words = _steps(True).set_index("message_id")
    rows = []
    for p in people.to_dict("records"):
        for plan in sc.chat_plan(p["group"]):
            for e in _form(p["session_id"], AFTER_FORM[plan["block"]]).get("part_e") or []:
                mid = e.get("message_id")
                s = steps.loc[mid] if mid in steps.index else {}
                w = words.loc[mid] if mid in words.index else {}
                rows.append({"pid": p["pid"], "condition": plan["condition"], "message_id": mid,
                             "part_e_word": e.get("word"), "part_e_arousal": e.get("arousal"),
                             "part_e_valence": e.get("valence"),
                             "llm_emotion": s.get("emotion"), "llm_confidence": s.get("confidence"),
                             "llm_emotion_used": s.get("emotion_used"), "words_only_used": w.get("emotion_used")})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["agree"] = df["llm_emotion_used"] == df["part_e_word"]
        df["agree_words_only"] = np.where(df["words_only_used"].isna(), np.nan,
                                          df["words_only_used"] == df["part_e_word"])
    return df


def agreement(df):
    """% of Part E messages where the look-back word equals the emotion the LLM used."""
    if df.empty:
        return pd.DataFrame()
    rows = []
    for name, part in [("all", df)] + list(df.groupby("condition")):
        known = part[~part["llm_emotion_used"].isin(["Unknown"]) & ~part["part_e_word"].isin(["Other"])]
        rows.append({"chats": name, "messages": len(part), "agree_pct": 100 * part["agree"].mean(),
                     "messages_without_unknown_or_other": len(known),
                     "agree_pct_without_unknown_or_other": 100 * known["agree"].mean() if len(known) else np.nan})
    return pd.DataFrame(rows).round(1)


def rules_fired(people):
    """How often each emotion (and so each reply rule) was used by the emotion-aware chatbot."""
    steps = _steps(False)
    steps = steps[steps["session_id"].isin(people["session_id"]) & steps["block"].isin([1, 2])]
    seen = steps[steps["seen_by_chatbot"] == 1]
    rows = [{"emotion": e, "has_rule": sc.REPLY_RULES[e] is not None,
             "times_used_emotion_aware": int((seen["emotion_used"] == e).sum()),
             "times_detected_normal": int(((steps["seen_by_chatbot"] == 0) & (steps["emotion_used"] == e)).sum())}
            for e in sc.EMOTIONS]
    df = pd.DataFrame(rows)
    total = df["times_used_emotion_aware"].sum()
    df["share_emotion_aware_pct"] = (100 * df["times_used_emotion_aware"] / total).round(1) if total else np.nan
    return df


def pauses(people):
    """Replies where a pause was allowed (logged by the study screen in the reply call's meta, if it does)."""
    calls = db.frame("SELECT session_id, meta_json FROM llm_calls WHERE kind='reply'")
    calls = calls[calls["session_id"].isin(people["session_id"])]
    allowed = calls["meta_json"].map(lambda m: bool(_json(m).get("allow_pause")))
    return int(allowed.sum()), len(calls)


def reply_length(people):
    """Average reply length in words for each chatbot (learning chats only)."""
    msgs = db.frame("SELECT m.session_id, m.content, p.condition, p.chatbot_label FROM messages m "
                    "JOIN phases p ON p.id = m.phase_id WHERE m.role='assistant' AND p.block IN (1, 2)")
    msgs = msgs[msgs["session_id"].isin(people["session_id"])]
    if msgs.empty:
        return pd.DataFrame()
    msgs["words"] = msgs["content"].fillna("").str.split().str.len()
    return (msgs.groupby("condition")["words"].agg(replies="count", mean_words="mean", sd_words="std",
                                                   median_words="median").reset_index().round(1))


# ---------------------------------------------------------------- commands
def summary(out_dir):
    people = participants()
    _show("Participants", people)
    included = people[people["included"]] if not people.empty else people
    table = scores(included) if not included.empty else pd.DataFrame()
    tests = paired_tests(table) if not table.empty else pd.DataFrame()
    _show("Scores per participant and chatbot", table.round(2) if not table.empty else table)
    _show("Normal vs emotion-aware (Wilcoxon signed-rank, paired). Main results first: "
          + ", ".join(MAIN), tests)
    lab = labels(included) if not included.empty else pd.DataFrame()
    agree = agreement(lab)
    _show("Label check: LLM emotion (emotion_used) vs Part E look-back word", agree)
    rules = rules_fired(included) if not included.empty else pd.DataFrame()
    _show("Reply rules: how often each emotion was used", rules)
    if not included.empty:
        n_pause, n_replies = pauses(included)
        print(f"\nPause allowed in {n_pause} of {n_replies} logged replies.")
    lengths = reply_length(included) if not included.empty else pd.DataFrame()
    _show("Reply length (words) per chatbot", lengths)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in [("participants", people), ("scores", table), ("wilcoxon", tests), ("labels", lab),
                     ("label_agreement", agree), ("rules_fired", rules), ("reply_length", lengths)]:
        df.to_csv(out_dir / f"{name}.csv", index=False)
    print(f"\nCSV files written to {out_dir}")


def words_only(out_dir, test_mode=False, redo=False, part_e_only=False):
    """Section 6.6: rerun the emotion step on every logged packet with the body data removed."""
    from emotion_step import detect_emotion, words_only_packet

    people = participants()
    included = people[people["included"]] if not people.empty else people
    steps = _steps(False)
    done = set(_steps(True)["message_id"])
    if part_e_only:
        wanted = set(labels(included)["message_id"]) if not included.empty else set()
        steps = steps[steps["message_id"].isin(wanted)]
    todo = steps if redo else steps[~steps["message_id"].isin(done)]
    print(f"Rerunning {len(todo)} emotion steps without body data ({'test mode' if test_mode else 'API'})...")
    for i, s in enumerate(todo.to_dict("records"), start=1):
        packet = _json(s["packet_json"])
        if not packet:
            continue
        packet = words_only_packet(packet)
        r = detect_emotion(packet, test_mode=test_mode)
        answer = {k: r[k] for k in ("emotion", "confidence", "body_summary", "words_summary", "reason")}
        db.add_emotion_step(s["session_id"], s["phase_id"], s["message_id"], packet, answer, r["emotion"],
                            r["confidence"], r["emotion_used"], seen_by_chatbot=False, model=r["model"],
                            latency_s=r["latency_s"], error=r["error"], words_only=True)
        db.log_llm_call(s["session_id"], s["phase_id"], kind="emotion_words_only", model=r["model"],
                        request=r["request"], response_text=r["raw"], latency_s=r["latency_s"], error=r["error"],
                        message_id=s["message_id"], meta={"emotion_used": r["emotion_used"], "test_mode": test_mode})
        if i % 20 == 0:
            print(f"  {i} / {len(todo)}")

    lab = labels(included) if not included.empty else pd.DataFrame()
    both = lab.dropna(subset=["words_only_used", "llm_emotion_used"]) if not lab.empty else lab
    if both.empty:
        _show("Sensors + words vs words only (agreement with Part E)", both)
        return
    a, b = both["agree"].astype(bool), both["agree_words_only"].astype(bool)
    only_sensors, only_words = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(only_sensors, only_sensors + only_words).pvalue if only_sensors + only_words else np.nan
    result = pd.DataFrame([{"messages": len(both), "agree_pct_sensors_and_words": round(100 * a.mean(), 1),
                            "agree_pct_words_only": round(100 * b.mean(), 1),
                            "right_only_with_sensors": only_sensors, "right_only_words_only": only_words,
                            "mcnemar_exact_p": p}])
    _show("Sensors + words vs words only (agreement with Part E)", result)
    out_dir.mkdir(parents=True, exist_ok=True)
    both.to_csv(out_dir / "words_only_labels.csv", index=False)
    result.to_csv(out_dir / "words_only_agreement.csv", index=False)
    print(f"\nCSV files written to {out_dir}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Study analysis (section 7 of the study plan).")
    parser.add_argument("command", choices=["summary", "words-only"])
    parser.add_argument("--out", default=str(OUT_DIR), help="folder for the CSV files")
    parser.add_argument("--test", action="store_true", help="words-only: no API calls (test-mode guesses)")
    parser.add_argument("--redo", action="store_true", help="words-only: rerun steps that were already rerun")
    parser.add_argument("--part-e-only", action="store_true", help="words-only: only messages shown in Part E")
    args = parser.parse_args(argv)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    if args.command == "summary":
        summary(Path(args.out))
    else:
        words_only(Path(args.out), test_mode=args.test, redo=args.redo, part_e_only=args.part_e_only)


if __name__ == "__main__":
    sys.exit(main())
