"""
All study material as plain data, copied word for word from the study plan
("Emotion-Aware Chatbot: Study Plan and Rule-Based Emotion Mapping", Nov 13, 2026).

Nothing here talks to the database or the LLM. The study screens, the prompts, the admin view and
analysis.py all read from this file, so a wording change only has to be made once.
Section numbers in the comments refer to the study plan.
"""
import re

# ---------------------------------------------------------------- 1. groups and participant IDs
# Four groups of 8, so order and topic are balanced. Each entry: (condition, topic) for chat 1, chat 2.
GROUPS = {"G1": [("normal", "A"), ("emotion", "B")],
          "G2": [("emotion", "A"), ("normal", "B")],
          "G3": [("normal", "B"), ("emotion", "A")],
          "G4": [("emotion", "B"), ("normal", "A")]}
GROUP_NAMES = list(GROUPS)
CONDITION_NAMES = {"normal": "Normal", "emotion": "Emotion-aware"}

_STUDY_PID = re.compile(r"P(0[1-9]|[1-9]\d)")


def normalize_pid(text):
    """'p1', '1', 'P01' -> 'P01'. Anything else (pilot IDs such as 'PILOT1' or 'X1') is kept, upper-cased."""
    pid = re.sub(r"\s+", "", str(text or "")).upper()
    m = re.fullmatch(r"P?0*(\d{1,2})", pid)
    if m and 1 <= int(m.group(1)) <= 99:
        return f"P{int(m.group(1)):02d}"
    return pid


def is_pilot(pid):
    """Real participants are P01-P99; every other ID is a pilot (their data is not used)."""
    return not _STUDY_PID.fullmatch(normalize_pid(pid))


def assign_group(pid):
    """P01 -> G1, P02 -> G2, P03 -> G3, P04 -> G4, P05 -> G1 ... Pilots cycle the same way by their number
    (an ID without a number counts as 1)."""
    digits = re.findall(r"\d+", normalize_pid(pid))
    n = int(digits[-1]) if digits else 1
    return GROUP_NAMES[(max(n, 1) - 1) % 4]


def chat_plan(group):
    """The two learning chats of a group, in order. The first chat is always 'Chatbot 1'."""
    return [{"block": i, "condition": condition, "topic": topic, "chatbot_label": f"Chatbot {i}"}
            for i, (condition, topic) in enumerate(GROUPS[group], start=1)]


# ---------------------------------------------------------------- who can join (sections 1, 5, 7)
INCLUSION = "Who can join: 18+, comfortable typing in English."
EXCLUSION = ("Who cannot: people with a heart condition or on heart-rate medicine, "
             "or who already know the topics well.")
PILOT_NOTE = "Also: add 4 extra people first as a pilot. Their data is not used."
SCREENING_QUESTION = ("Screening (at sign-up, not in the session): \"Do you have a heart condition, or take "
                      "medicine that affects your heart rate?\" Yes means they cannot take part. "
                      "Don't store the answer.")
EXCLUSION_NOTE = ("Prior knowledge (Form 1, Q9-10): anyone answering 4 or 5 is excluded. "
                  "Pilot data is not used.")

ETHICS_NOTES = [
    "Get Plaksha ethics committee approval before running anyone. Apply first; it takes the longest.",
    "Use IDs only (P01–P32). Keep raw sensor data on the lab computer. Process webcam video live and never "
    "save it. Send only chat text and the computed numbers to OpenAI, never video or names. Mention the "
    "webcam in the consent form.",
    "People can stop and have their data deleted at any time.",
]
PILOT_CHECKS = [
    "Does the timer actually push heart-rate and pupil z-scores above 1 for most pilots?",
    "Do both quizzes get similar scores?",
    "Does a break suggestion fire at most about once per chat?",
    "Does the session fit in 80 minutes?",
]
QUIZ_PILOT_NOTE = ("In the pilot, aim for an average score of about 50–60%: high enough that people engage, low "
                   "enough that nobody gets everything right. Check that both quizzes land close to each other, "
                   "and swap a question if one quiz is clearly easier.")
CHECKLIST = [
    "Apply for ethics approval",
    "Choose sensors and check that they stream live into Python",
    "Build the sensor code and the emotion step (section 6) and test it on your K-EmoCon replay",
    "Write both system prompts",
    "Build the screens: warm-up chat, timer and goals, quiz, Forms 1–4",
    "Pilot with 4 people, adjust, then freeze everything",
    "Run 32 people, 8 per group",
    "Analyse and write up",
]

# ---------------------------------------------------------------- 2. one session, step by step
SESSION_STEPS = [
    {"min": "0–7", "start": 0, "end": 7, "step": "Welcome",
     "what": "Explain, sign consent, fill Form 1 (Start)"},
    {"min": "7–14", "start": 7, "end": 14, "step": "Sensors",
     "what": "Put on the ECG strap, PPG and eye tracker; calibrate the eye tracker; "
             "check every signal is coming in"},
    {"min": "14–20", "start": 14, "end": 20, "step": "Calm baseline",
     "what": "1 min sitting quietly + 3 min easy warm-up chat"},
    {"min": "20–28", "start": 20, "end": 28, "step": "Chat 1",
     "what": "Learn the first topic with Chatbot 1 (8 min timer)"},
    {"min": "28–32", "start": 28, "end": 32, "step": "Quiz 1", "what": "10 questions, 4 min"},
    {"min": "32–40", "start": 32, "end": 40, "step": "Form", "what": "Form 2 (After Chatbot 1)"},
    {"min": "40–45", "start": 40, "end": 45, "step": "Rest",
     "what": "1 min quiet (chat 2 uses the first baseline)"},
    {"min": "45–53", "start": 45, "end": 53, "step": "Chat 2",
     "what": "Learn the second topic with Chatbot 2 (8 min timer)"},
    {"min": "53–57", "start": 53, "end": 57, "step": "Quiz 2", "what": "10 questions, 4 min. Take sensors off"},
    {"min": "57–65", "start": 57, "end": 65, "step": "Form", "what": "Form 3 (After Chatbot 2)"},
    {"min": "65–73", "start": 65, "end": 73, "step": "Compare", "what": "Form 4 (Comparison) + short interview"},
    {"min": "73–78", "start": 73, "end": 78, "step": "Debrief", "what": "Explain the study, answer questions"},
]
ROOM_NOTE = ("Keep the room the same for everyone: same lights, same screen brightness, same chair. "
             "Pupil size changes with light.")
SCREEN_NOTE = ("Each person gets one screen with three parts: the chat window, a countdown timer, and a box with "
               "the learning goals. Phone away, no other tabs, no notes. The chatbot is their only source.")

# ---------------------------------------------------------------- 3.1 what you say (read it the same way every time)
SCRIPTS = {
    "welcome": ("Today you will learn two short topics with a chatbot, with a short quiz after each. "
                "Sensors record your heart rate and where you look. You can stop at any time."),
    "sensors": "Sit comfortably. When you are not typing, please rest this hand on the desk.",
    "baseline": "Sit back and look at the screen for 1 minute.",
    # PDF: "You have 8 minutes to learn about [topic] using Chatbot [1 / 2]. ..." -> label is "Chatbot 1" / "Chatbot 2"
    "before_chat": ("You have {minutes} minutes to learn about {topic}. Ask anything you like. "
                    "Then there is a 10-question quiz on these points, and your score is compared with the average."),
    "before_quiz": "Answer all 10 questions. If you are not sure, make your best guess.",
    "rest": "Relax for 1 minute.",
    "look_back": ("Here are a few of your messages from this chat. For each one, think back to how you felt when "
                  "you wrote it."),
    "debrief": ("Thank you! One chatbot could see your sensor signals and changed how it replied; the other could "
                "not. The timer and the score comparison were there to add a bit of pressure. Your score is not "
                "shared with anyone. Any questions? You can still ask us to delete your data."),
}
QUIET_NOTE = "If someone goes quiet during a chat, do not step in. Note it, and let the chatbot handle it."

# ---------------------------------------------------------------- 3.2 warm-up chat (baseline)
WARMUP_OPENER = "Hi! How do you like to spend a free weekend?"
WARMUP_NOTE = ("Keep this chat light. It only gives you each person's calm signal levels while typing and "
               "reading.")

# ---------------------------------------------------------------- 3.3 what is on screen for each topic
GOALS_INTRO = "You have 8 minutes. The quiz will cover these points:"
TOPICS = {
    "A": {"title": "How your body fights germs",
          "name": "the immune system",
          "goals": [
              "Innate vs adaptive immunity: how they differ in speed and targeting, and how dendritic cells link "
              "the two by showing pieces of germs to T cells",
              "Inflammation: what causes the redness, heat and swelling, and what neutrophils and macrophages do",
              "Antibodies vs T cells: what B cells and antibodies attack, how killer T cells spot infected cells, "
              "and why helper T cells are needed for both",
              "Memory: why a second infection is faster and stronger, how vaccines work, why some need yearly "
              "updates (like flu), and borrowed (passive) vs self-made (active) immunity",
          ]},
    "B": {"title": "How your body controls blood sugar",
          "name": "how the body controls blood sugar",
          "goals": [
              "Why the body keeps blood sugar in a narrow range, and why liver glycogen can raise blood sugar but "
              "muscle glycogen cannot",
              "Insulin: which pancreas cells make it, and the ways it lowers blood sugar",
              "Glucagon: which cells make it, how the liver raises blood sugar in short and long fasts, and what "
              "happens to blood sugar during exercise",
              "Type 1 vs type 2 diabetes: the cause, insulin levels in each, and why too much insulin is dangerous",
          ]},
}

# Side-panel checklist: the same goals as short points, each with how deep to go (what the quiz asks).
POINTS = {
    "A": [("Innate vs adaptive immunity",
           "How they differ in speed and targeting, and how dendritic cells link them by showing pieces of "
           "germs to T cells."),
          ("Inflammation",
           "What causes the redness, heat and swelling, and what neutrophils and macrophages do."),
          ("Antibodies vs T cells",
           "What B cells and antibodies attack, how killer T cells spot infected cells, and why helper T cells "
           "are needed for both."),
          ("Memory and vaccines",
           "Why a second infection is faster and stronger, how vaccines work, why flu needs yearly updates, and "
           "borrowed (passive) vs self-made (active) immunity.")],
    "B": [("Why blood sugar is kept steady",
           "Why it stays in a narrow range, and why liver glycogen can raise blood sugar but muscle glycogen "
           "cannot."),
          ("Insulin",
           "Which pancreas cells make it, and the ways it lowers blood sugar."),
          ("Glucagon and exercise",
           "Which cells make it, how the liver raises blood sugar in short and long fasts, and what happens "
           "during exercise."),
          ("Type 1 vs type 2 diabetes",
           "The cause of each, insulin levels in each, and why too much insulin is dangerous.")],
}
CHECKLIST_INTRO = ("Work through these points at your own pace. Ask the chatbot about anything. "
                   "Tick a point when you could explain it to someone else.")


# ---------------------------------------------------------------- 4. the two quizzes (4 minutes, 10 questions)
QUIZZES = {
    "A": [
        {"q": "Which cell links innate and adaptive immunity by showing pieces of germs to T cells?",
         "options": {"a": "Neutrophil", "b": "Dendritic cell", "c": "Plasma cell", "d": "Red blood cell"},
         "answer": "b"},
        {"q": "Why does an inflamed area turn red and swell?",
         "options": {"a": "Bacteria release a red pigment", "b": "Skin cells divide quickly",
                     "c": "Blood vessels widen and leak, so more blood and fluid reach the area",
                     "d": "Antibodies are red"},
         "answer": "c"},
        {"q": "Antibodies are most useful against:",
         "options": {"a": "Germs and toxins in the blood and body fluids", "b": "Viruses hidden inside body cells",
                     "c": "Only cancer cells", "d": "Damaged tissue"},
         "answer": "a"},
        {"q": "How does a killer T cell know a body cell is infected?",
         "options": {"a": "The cell is larger", "b": "The cell has no nucleus", "c": "The cell is coated in mucus",
                     "d": "The cell shows pieces of the virus on its surface (on MHC molecules)"},
         "answer": "d"},
        {"q": "Compared with the first time, the response to a germ seen before is:",
         "options": {"a": "Slower but bigger", "b": "Smaller and slower",
                     "c": "Faster and bigger, because of memory cells", "d": "Only innate"},
         "answer": "c"},
        {"q": "Why is the flu vaccine given every year, while the measles vaccine protects for decades?",
         "options": {"a": "Flu viruses keep changing their surface, so old memory cells may not recognise new strains",
                     "b": "The flu vaccine is weaker", "c": "Measles is a bacterium",
                     "d": "Memory cells only last a year"},
         "answer": "a"},
        {"q": "A drug blocks helper T cells. What is most likely?",
         "options": {"a": "Only the skin barrier fails", "b": "Inflammation stops completely",
                     "c": "Red blood cell count rises",
                     "d": "Both antibody production and killer T cell responses get weaker"},
         "answer": "d"},
        {"q": "A patient's neutrophils do not work. What problem shows up first?",
         "options": {"a": "No antibodies after a vaccine",
                     "b": "Frequent bacterial infections soon after exposure, because the fast first response fails",
                     "c": "Allergies disappear", "d": "No memory cells form"},
         "answer": "b"},
        {"q": "A newborn has antibodies from the mother but no memory cells for those germs. What happens over the "
              "next few months?",
         "options": {"a": "Protection fades as the borrowed antibodies break down", "b": "Protection gets stronger",
                     "c": "The baby is immune for life", "d": "Nothing changes"},
         "answer": "a"},
        {"q": "Two people catch the same new virus. X was vaccinated against it 2 years ago; Y was not. On day 3, "
              "what is most likely?",
         "options": {"a": "Both have the same antibody levels", "b": "Y has more antibodies",
                     "c": "X already has far more antibodies, because memory B cells responded quickly",
                     "d": "Neither has any antibodies"},
         "answer": "c"},
    ],
    "B": [
        {"q": "Why does the body keep blood sugar in a narrow range?",
         "options": {"a": "Muscles cannot use fat", "b": "The kidneys need sugar to work",
                     "c": "The brain relies mainly on glucose for energy", "d": "It keeps body temperature steady"},
         "answer": "c"},
        {"q": "Muscle glycogen cannot raise blood sugar for the rest of the body mainly because:",
         "options": {"a": "Muscle keeps its glucose for its own use; only the liver releases glucose into the blood",
                     "b": "Muscle has no glycogen", "c": "Insulin blocks it", "d": "Muscle glycogen turns into fat"},
         "answer": "a"},
        {"q": "Which cells release insulin and glucagon?",
         "options": {"a": "Both come from the liver", "b": "Insulin from alpha cells, glucagon from beta cells",
                     "c": "Both come from the kidneys",
                     "d": "Insulin from beta cells, glucagon from alpha cells, both in the pancreas"},
         "answer": "d"},
        {"q": "How does insulin lower blood sugar?",
         "options": {"a": "It destroys glucose in the blood",
                     "b": "It helps muscle and fat cells take in glucose, and makes the liver store glucose instead "
                          "of releasing it",
                     "c": "It sends glucose into the urine", "d": "It turns glucose into protein"},
         "answer": "b"},
        {"q": "After more than a day without food, liver glycogen is mostly used up. How does blood sugar stay up?",
         "options": {"a": "The liver makes new glucose from other materials, such as amino acids, driven by glucagon",
                     "b": "Insulin rises", "c": "Muscles release their glycogen into the blood",
                     "d": "It cannot stay up"},
         "answer": "a"},
        {"q": "Arjun eats a big plate of rice. What is the right order of events?",
         "options": {"a": "Glucagon rises → blood sugar rises further", "b": "Insulin rises before blood sugar does",
                     "c": "Blood sugar falls → insulin rises",
                     "d": "Blood sugar rises → insulin rises → cells take in glucose → blood sugar comes back down"},
         "answer": "d"},
        {"q": "A person with type 1 diabetes injects their usual insulin but then skips the meal. What is the risk?",
         "options": {"a": "Very high blood sugar", "b": "Very low blood sugar",
                     "c": "No effect, because insulin needs food to work",
                     "d": "The pancreas starts making insulin again"},
         "answer": "b"},
        {"q": "Early type 2 diabetes often shows high blood sugar together with normal or even high insulin. Why?",
         "options": {"a": "The pancreas has been destroyed", "b": "Glucagon has stopped",
                     "c": "Cells respond poorly to insulin, so the pancreas makes extra to make up for it",
                     "d": "Insulin cannot reach the blood"},
         "answer": "c"},
        {"q": "Why can exercise lower blood sugar even when insulin is low?",
         "options": {"a": "Working muscles can take in glucose without needing much insulin",
                     "b": "Sweat removes sugar", "c": "Exercise destroys glucose",
                     "d": "The liver stops storing glycogen"},
         "answer": "a"},
        {"q": "A new drug makes body cells more sensitive to insulin. Who would it help most?",
         "options": {"a": "Someone with type 1 diabetes, who makes no insulin", "b": "Someone with type 2 diabetes",
                     "c": "Someone with low blood sugar", "d": "Someone who has been fasting"},
         "answer": "b"},
    ],
}
QUIZ_TITLES = {"A": "Quiz A: How your body fights germs", "B": "Quiz B: How your body controls blood sugar"}


def score_quiz(topic, answers):
    """Number of correct answers. answers: question index (0-9, the position in QUIZZES[topic]; int or str)
    -> chosen letter 'a'-'d'. Unanswered questions (missing or None) count as wrong."""
    given = {int(k): (v or "").strip().lower() for k, v in (answers or {}).items()}
    return sum(given.get(i) == q["answer"] for i, q in enumerate(QUIZZES[topic]))


# ---------------------------------------------------------------- 5. the forms
# Question types: number, text, textarea, radio (options), scale (whole numbers min..max with low/high labels),
# slider (0-100 with low/high labels). "sam": "valence"/"arousal" = show the Self-Assessment Manikin row of
# 9 figures above that scale (notes for the team, section 5).
FORMS_OVERVIEW = [
    {"form": "1. Start", "when": "After consent, before sensors go on",
     "why": "Who they are, things that change body signals, what they already know, how they feel before starting",
     "time": "3 min"},
    {"form": "2. After Chatbot 1", "when": "Right after Quiz 1",
     "why": "How the first chat felt, how the chatbot treated them, how they felt at each message", "time": "8 min"},
    {"form": "3. After Chatbot 2", "when": "Right after Quiz 2",
     "why": "Exactly the same questions, for the second chat", "time": "8 min"},
    {"form": "4. Comparison", "when": "At the end", "why": "Which chatbot they preferred, and why", "time": "3 min"},
]

YES_NO = ["Yes", "No"]
_CHATBOTS = ["Chatbot 1", "Chatbot 2", "No difference"]


def _scale(key, text, lo, hi, low, high, required=True, **extra):
    return {"key": key, "text": text, "type": "scale", "min": lo, "max": hi, "low": low, "high": high,
            "required": required, **extra}


def _slider(key, text, low, high):
    return {"key": key, "text": text, "type": "slider", "min": 0, "max": 100, "low": low, "high": high,
            "required": True}


def _radio(key, text, options, required=True, **extra):
    return {"key": key, "text": text, "type": "radio", "options": options, "required": required, **extra}


def _feel_now(prefix, n_happy, n_calm):
    """The two Self-Assessment Manikin questions used in Form 1 and Part A of Forms 2/3."""
    return [_scale(f"{prefix}_q{n_happy}", "How do you feel right now?", 1, 9, "Very unhappy", "Very happy",
                   sam="valence"),
            _scale(f"{prefix}_q{n_calm}", "How calm or worked up do you feel right now?", 1, 9, "Very calm",
                   "Very worked up", sam="arousal")]


FORM1 = [
    {"title": "About you", "intro": "", "questions": [
        {"key": "f1_q1", "text": "Age", "type": "number", "min": 18, "max": 99, "required": True},
        {"key": "f1_q2", "text": "Gender", "type": "select", "options": ["Male", "Female", "Other"],
         "required": True},
        _radio("f1_q4", "How often do you use AI chatbots?", ["Never", "Monthly", "Weekly", "Daily"]),
        _radio("f1_q5", "Do you wear glasses today?", YES_NO, help="(contacts are fine)"),
        _radio("f1_q6", "Did you have tea, coffee or an energy drink in the last 2 hours?", YES_NO),
        _radio("f1_q7", "Did you exercise in the last hour?", YES_NO),
        {"key": "f1_q8", "text": "How many hours did you sleep last night?", "type": "number", "min": 0, "max": 24,
         "required": True},
    ]},
    {"title": "What you already know", "intro": "", "questions": [
        _scale("f1_q9", "How much do you know about how the immune system works?", 1, 5, "Nothing", "A lot"),
        _scale("f1_q10", "How much do you know about how the body controls blood sugar?", 1, 5, "Nothing", "A lot"),
    ]},
    {"title": "How you feel right now", "intro": "", "questions": _feel_now("f1", 11, 12)},
]
FORM1_KEYS = {"happy": "f1_q11", "calm_worked_up": "f1_q12", "knows_A": "f1_q9", "knows_B": "f1_q10"}

# ---- PETS: Perceived Empathy of Technology Scale (Part C)
# Verified word for word against Table 1 of Schmidmaier, Rupp, Cvetanova & Mayer, "Perceived Empathy of
# Technology Scale (PETS)", CHI '24, doi:10.1145/3613904.3642035. Source checked (authors' PDF, LMU Munich):
# https://www.medien.ifi.lmu.de/pubdb/publications/pub/schmidmaier2024perceivedempathy/schmidmaier2024perceivedempathy.pdf
# The paper: "To be used with randomized 101-point sliders ranging from strongly disagree to strongly agree."
# Scoring (paper section 8.1): mean per subscale; total = subscale means weighted by item count (6 ER + 4 UT),
# i.e. the mean of all 10 items, 0-100.
PETS_VERIFIED = True
PETS_ITEMS = [
    ("E1", "The system considered my mental state."),
    ("E2", "The system seemed emotionally intelligent."),
    ("E3", "The system expressed emotions."),
    ("E4", "The system sympathized with me."),
    ("E5", "The system showed interest in me."),
    ("E6", "The system supported me in coping with an emotional situation."),
    ("U1", "The system understood my goals."),
    ("U2", "The system understood my needs."),
    ("U3", "I trusted the system."),
    ("U4", "The system understood my intentions."),
]
PETS_SUBSCALES = {"ER": "Emotional Responsiveness", "UT": "Understanding and Trust"}
PETS_KEYS = [f"fa_pets_{code.lower()}" for code, _ in PETS_ITEMS]

FORM_AFTER = [
    {"title": "Part A: How you feel now", "intro": "", "questions": _feel_now("fa", 1, 2)},
    {"title": "Part B: How hard was it?", "intro": "Slider 0–100, Very low – Very high", "questions": [
        _slider("fa_q3", "How mentally demanding was the task?", "Very low", "Very high"),
        _slider("fa_q4", "How physically demanding was the task?", "Very low", "Very high"),
        _slider("fa_q5", "How hurried or rushed did you feel?", "Very low", "Very high"),
        _slider("fa_q6", "How successful were you at what you were asked to do?", "Perfect", "Failure"),
        _slider("fa_q7", "How hard did you have to work to get there?", "Very low", "Very high"),
        _slider("fa_q8", "How stressed, irritated or discouraged did you feel?", "Very low", "Very high"),
    ]},
    {"title": "Part C: How did the chatbot treat you?",
     "intro": "10 statements, slider 0–100, Strongly disagree – Strongly agree, in random order.",
     "randomize": True,
     "questions": [_slider(key, text, "Strongly disagree", "Strongly agree")
                   for key, (_, text) in zip(PETS_KEYS, PETS_ITEMS)]},
    {"title": "Part D: More about the chatbot", "intro": "1 Strongly disagree – 7 Strongly agree", "questions": [
        _scale(f"fa_q{n}", text, 1, 7, "Strongly disagree", "Strongly agree")
        for n, text in [(9, "The chatbot understood how I felt."),
                        (10, "Its tone suited my situation."),
                        (11, "Its replies were the right length."),
                        (12, "It helped me make progress."),
                        (13, "I felt calmer after the chat than before it."),
                        (14, "I would use this chatbot to study again.")]]},
]
FORM_AFTER_NOTE = "Show \"Chatbot 1\" or \"Chatbot 2\" at the top of Forms 2 and 3."
FORM_AFTER_KEYS = {"happy": "fa_q1", "calm_worked_up": "fa_q2", "frustration": "fa_q8",
                   "tlx": ["fa_q3", "fa_q4", "fa_q5", "fa_q6", "fa_q7", "fa_q8"],
                   "part_d": [f"fa_q{n}" for n in range(9, 15)]}

# Part E: shown once per selected message (see part_e.py); stored in the form2/form3 answers as
# "part_e": [{"message_id", "arousal", "valence", "word"}]
PART_E_WORDS = ["Frustrated", "Anxious", "Confused", "Under pressure", "Interested", "Bored", "Tired", "Calm",
                "Neutral", "Other"]
PART_E = {
    "title": "Part E: A few of your messages",
    "intro": ("Here are a few messages you sent in this chat. For each one, think back to how you felt when you "
              "wrote it."),
    "questions": [
        _scale("arousal", "How calm or worked up were you when you wrote this?", 1, 5, "Very calm", "Very worked up"),
        _scale("valence", "How negative or positive did you feel?", 1, 5, "Very negative", "Very positive"),
        _radio("word", "Which word fits best?", PART_E_WORDS),
    ],
    "words": PART_E_WORDS,
}
PART_E_NOTE = ("Part E picks messages automatically: only the messages where the detected emotion changed from the "
               "previous one. Show at most 5 (if more, the 5 biggest changes); if nothing changed, show 2 random "
               "messages. Never tell participants why these messages were picked.")

FORM4 = [
    {"title": "Form 4: Comparison", "intro": "", "questions": [
        _radio("f4_q1", "Which chatbot did you prefer?", _CHATBOTS),
        {"key": "f4_q2", "text": "Why? (a few lines)", "type": "textarea", "required": True},
        _radio("f4_q3", "Which chatbot's replies suited your mood better?", _CHATBOTS),
        _radio("f4_q4", "Which chatbot helped you learn more?", _CHATBOTS),
        _radio("f4_q5", "Did one chatbot seem to notice how you were feeling?", ["No", "Chatbot 1", "Chatbot 2"]),
        {"key": "f4_q6", "text": "Did any reply feel wrong, too personal or annoying? Which one, and why?",
         "type": "textarea", "required": False},
        _scale("f4_q7", "How comfortable are you with a chatbot using your body signals?", 1, 7, "Not at all", "Very"),
    ]},
]

# Then a short spoken interview (5 min, audio with permission), asked by the researcher.
INTERVIEW_NOTE = "Then a short spoken interview (5 min, audio with permission):"
INTERVIEW_QUESTIONS = [
    "Which chatbot would you use the night before an exam? Why?",
    "Was there a moment when a chatbot seemed to notice how you felt? What did it do?",
    "Did a pause or breathing suggestion help, or did it get in the way?",
    "What would you want to control if a chatbot read your body signals?",
]

# Notes for the team (not shown to participants)
FORM_NOTES = [
    {"part": "Form 1, Q1–8", "measures": "Who took part; caffeine, exercise and sleep change heart rate and pupil size",
     "source": "Your own"},
    {"part": "Form 1, Q9–10", "measures": "Prior knowledge. Anyone answering 4 or 5 is excluded",
     "source": "Your own"},
    {"part": "Form 1, Q11–12 and Part A", "measures": "Mood before and after; shows whether the chat calmed them",
     "source": "Self-Assessment Manikin: show its row of 9 figures above each scale"},
    {"part": "Part B", "measures": "Workload and frustration", "source": "NASA-TLX, 6 standard questions"},
    {"part": "Part C", "measures": "How empathetic the chatbot felt (main result)",
     "source": "PETS: paste its 10 statements word for word from Table 1 of the paper in Sources"},
    {"part": "Part D", "measures": "The specific things your chatbot claims to do", "source": "Your own"},
    {"part": "Part E", "measures": "Whether the emotion labels were right", "source": "Your own"},
    {"part": "Form 4", "measures": "Direct choice between the two chatbots", "source": "Your own"},
]

# ---------------------------------------------------------------- 6. emotions and reply rules
EMOTIONS = ["Frustrated", "Anxious", "Confused", "Under pressure", "Interested", "Bored", "Tired", "Calm",
            "Neutral", "Unknown"]

# 6.7 How the reply changes. None = same as the normal chatbot.
REPLY_RULES = {
    # Nov 24: concrete length, structure and opening move, so the emotion-aware replies differ visibly.
    # Pauses and breaks are not in the rules: the pause permission is added separately (study_prompts.py).
    "Frustrated": ("At most 60 words. Start by making the difficulty feel normal (for example \"This part trips up "
                   "a lot of people\"). Give one small next step only, use no new terms, and keep a calm tone"),
    "Anxious": ("Under 80 words. First say how far they have come (for example \"You have already covered 2 of the "
                "4 points\"), then give one small next step, in a calm, steady tone"),
    "Confused": ("Start with \"Let's try it another way.\" Explain the same idea with one everyday analogy, use no "
                 "new terms, and end with one simple yes/no question to check they follow"),
    "Under pressure": ("At most 3 short bullet points, each tied to a quiz point. No extras, side notes or "
                       "tangents"),
    "Tired": ("Under 70 words. Recap what they have covered in 3 short bullet points, then ask one easy "
              "question"),
    "Bored": ("Under 80 words. Open with a surprising fact or a quick challenge, and ask them to guess before you "
              "explain"),
    "Interested": ("Go deeper: 150 to 250 words on how it works, with the cells and steps involved, then ask one "
                   "harder \"why\" question"),
    "Calm": None,
    "Neutral": None,
    "Unknown": None,
}
# The two rules for every reply (6.7), as written in the plan.
REPLY_GLOBAL_RULES = [
    "Never mention sensors or say \"I can tell you're stressed\"; GuideAI found that telling people their state "
    "can make them more anxious.",
    "Offer a pause at most once every 5 minutes, and only if Frustrated or Anxious has lasted about 2 minutes.",
]

# 6.1 / 6.2 sensors and what each signal tells you (for the researcher and admin views)
SENSORS = [
    {"sensor": "ECG chest strap", "reads": "Heart rate; heart-rate variability (RMSSD, pNN50)",
     "notes": "Main heart source: the most accurate beat timing"},
    {"sensor": "PPG (finger or wrist)", "reads": "Pulse rate; pulse amplitude (how strong each pulse is)",
     "notes": "Backup for heart rate. Pulse amplitude drops when someone gets stressed"},
    {"sensor": "ECG + PPG together",
     "reads": "Pulse arrival time: the delay from the heartbeat (ECG) to the pulse reaching the finger (PPG)",
     "notes": "Gets shorter when someone is worked up. Optional; needs both streams in sync"},
    {"sensor": "Face-mounted eye tracker", "reads": "Pupil size, fixation length, blinks",
     "notes": "Use only while they look at the screen"},
    {"sensor": "Webcam",
     "reads": "Face: frowning (brow lowering), smiling, eye openness, yawns. Body: leaning in or slumping, head "
              "drop, fidgeting",
     "notes": "Use MediaPipe face and pose landmarks, which come ready-made (you train nothing), and compute simple "
              "distances between landmarks"},
]
SENSOR_RULES = ("Three practical rules. Use eye data only while the person is reading the screen; while typing they "
                "look at the keyboard. Keep the PPG hand as still as possible, since movement ruins the PPG signal. "
                "Process webcam video live on the lab computer and keep only the numbers; never save or send the "
                "video.")
# signal -> (name, sensor, goes up when the person is..., goes down when the person is...)
SIGNAL_INFO = {
    "heart_rate_bpm": ("Heart rate", "ECG (PPG as backup)", "Stressed, putting in effort, excited", "Relaxed, tired"),
    "rmssd_ms": ("Heart-rate variability (RMSSD)", "ECG", "Relaxed, calm", "Stressed, under pressure"),
    "pnn50_pct": ("Heart-rate variability (pNN50)", "ECG", "Relaxed, calm", "Stressed, under pressure"),
    "ppg_amplitude": ("Pulse amplitude", "PPG", "Relaxed",
                      "Stressed, worked up (blood vessels in the fingers tighten)"),
    "pulse_arrival_ms": ("Pulse arrival time", "ECG + PPG", "Relaxed", "Worked up, stressed"),
    "pupil_mm": ("Pupil size", "Eye tracker", "Thinking hard, worked up", "Tired, bored (it also changes with light)"),
    "fixation_ms": ("Fixation length", "Eye tracker", "Focused, reading something hard", "Bored, distracted, tired"),
    "blinks_per_min": ("Blinks per minute", "Eye tracker", "Tired, bored", "Concentrating hard"),
    "frown": ("Frowning", "Webcam", "Confused, frustrated, concentrating", "Relaxed"),
    "smile": ("Smiling", "Webcam", "Pleased, interested, amused", "Frustrated, bored"),
    "eye_openness": ("Eye openness", "Webcam", "Alert", "Tired (drooping eyelids, yawning)"),
    "lean_in": ("Leaning in", "Webcam", "Engaged", "Bored or tired (slumping, head dropping)"),
    "movement": ("Fidgeting", "Webcam", "Restless, anxious, bored", "Focused"),
}
