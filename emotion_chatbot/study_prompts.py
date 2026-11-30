"""
System prompts for the study chatbots (LLM call 2, the reply).

Warm-up chat: a light, friendly normal chatbot (section 3.2), no emotion information.
Learning chats: the tutor prompt of section 3.4, the same in both conditions. The emotion-aware chatbot also gets
the detected emotion (section 6.5), the reply rule for it and the two rules for every reply (section 6.7).
For Calm, Neutral and Unknown it gets the tutor prompt only, so it replies exactly like the normal chatbot.
"""
import config
from study_content import EMOTIONS, REPLY_RULES, TOPICS

WARMUP_PROMPT = ("You are a friendly chatbot having a light, easy chat with the user about everyday things, such as "
                 "how they like to spend their free time. Keep every reply short (one to three sentences), warm and "
                 "relaxed, and usually end with one simple question so the chat keeps going. Keep the chat light: do "
                 "not teach, quiz or give advice unless asked, and stay away from stressful or serious subjects.")

STRESS_FAMILY = ("Frustrated", "Anxious")     # may get a 30-second pause after lasting a while
TIRED_FAMILY = ("Tired",)                     # may get a short break suggestion ("if it lasts")

RULES_FOR_EVERY_REPLY = (
    "Rules for every reply:\n"
    "- Never mention sensors, body signals or the detected emotion, and never say things like \"I can tell "
    "you're stressed\". Change only how you reply: length, tone, pace and structure.\n"
    "- Do not offer a pause, a break or a breathing exercise unless this prompt says that you may in this reply.")

PAUSE_STRESS = ("In this reply you may offer a 30-second pause once (for example, one slow breath before the next "
                "step), in a single short sentence.")
PAUSE_TIRED = "In this reply you may suggest a short break, in a single short sentence."


def tutor_prompt(topic):
    """Section 3.4, filled in for topic 'A' or 'B'. Never includes the quiz questions."""
    t = TOPICS[topic]
    goals = "\n".join(f"{i}. {g}" for i, g in enumerate(t["goals"], start=1))
    return (f"You are a tutor. The user has {config.CHAT_SEC // 60} minutes to learn {t['name']}. "
            f"Help them reach these goals:\n{goals}\nUse plain words and answer what they ask.\n\n"
            "The user sees these goals beside the chat as a numbered checklist of points to cover. Go through "
            "them in order, and when you start a point, name it (for example \"Point 1: ...\").\n"
            "Teach in two stages and lead the lesson yourself:\n"
            "1. Basics: start right away with the basic ideas behind the goals, one small step at a time, "
            "with simple examples, and check that the user follows.\n"
            "2. When the basics are covered, ask exactly one question: whether they want to go deeper now or "
            "want more time on the basics. If they want to go forward, go deeper into the goals: how it works "
            "in detail, the cells and steps involved, and harder examples. If they want more time, stay at the "
            "basic level: explain again in another way, give examples, answer their questions, and later ask "
            "again whether they are ready to go deeper.\n"
            "Give full, clear explanations: explain the why and the how, use an example or analogy where it "
            "helps, and break longer explanations into short paragraphs or numbered steps. When the user asks a "
            "question, answer it completely and in as much depth as they want, even if it leaves the plan for a "
            "moment; then bring them back to the goals. End each message with a question or a clear next step.")


OPENING_REQUEST = ("(The user has just opened the chat and has not written anything yet. Start the lesson now: "
                   "greet them in one short sentence, then begin with the first basic idea and end with a simple "
                   "question to check they follow.)")


def _conf(confidence):
    return f"{round(float(confidence or 0), 2):g}"


def emotion_line(emotion, confidence):
    """Section 6.5: 'Detected emotion: Frustrated (confidence 0.8). Follow the reply rule for Frustrated.
    Never mention sensors.'"""
    return (f"Detected emotion: {emotion} (confidence {_conf(confidence)}). "
            f"Follow the reply rule for {emotion}. Never mention sensors.")


def build_reply_prompt(topic, condition, emotion_used, confidence, allow_pause):
    """Returns (system prompt, short description of what was injected, for the log).
    condition 'normal': tutor prompt only. 'emotion': tutor prompt + emotion line + reply rule + the two rules
    for every reply (+ pause permission when allow_pause). No rule for the emotion (Calm, Neutral, Unknown, or no
    emotion yet) = tutor prompt only, the same as the normal chatbot."""
    base = tutor_prompt(topic)
    if condition != "emotion":
        return base, "normal: tutor prompt only"
    emotion = emotion_used if emotion_used in EMOTIONS else "Unknown"
    rule = REPLY_RULES.get(emotion)
    if rule is None:
        return base, f"emotion-aware: {emotion} ({_conf(confidence)}) -> no rule, same as normal"
    parts = [base, f"{emotion_line(emotion, confidence)}\nReply rule for {emotion}: {rule}.\n"
                   "For this reply, this rule replaces the length and style instructions above.",
             RULES_FOR_EVERY_REPLY]
    pause = allow_pause and emotion in STRESS_FAMILY + TIRED_FAMILY
    if pause:
        parts.append(PAUSE_STRESS if emotion in STRESS_FAMILY else PAUSE_TIRED)
    injected = f"emotion-aware: {emotion} ({_conf(confidence)}) -> rule" + ("; pause allowed" if pause else "")
    return "\n\n".join(parts), injected


def _family(emotion):
    if emotion in STRESS_FAMILY:
        return "stress"
    if emotion in TIRED_FAMILY:
        return "tired"
    return None


class PauseGate:
    """Decides when a pause may be offered (section 6.7): Frustrated or Anxious (or Tired, for its "suggest a short
    break if it lasts" rule) has been the detected emotion without a break for at least PAUSE_AFTER_SEC, and no pause
    was offered in the last PAUSE_GAP_SEC. Frustrated and Anxious count as one streak. Any other emotion (Unknown
    included) ends the streak. Plain attributes only, so it can live in st.session_state; use one gate per chat."""

    def __init__(self):
        self.family = None       # "stress", "tired" or None
        self.since = None        # time the current streak started
        self.last_offer = None   # time a pause was last allowed

    def update(self, emotion_used, t):
        """Call once per user message with the emotion used and the time (Unix seconds).
        True = a pause may be offered in this reply (and counts as offered from now on)."""
        family = _family(emotion_used)
        if family != self.family:
            self.family, self.since = family, t
        if family is None or t - self.since < config.PAUSE_AFTER_SEC:
            return False
        if self.last_offer is not None and t - self.last_offer < config.PAUSE_GAP_SEC:
            return False
        self.last_offer = t
        return True

    def to_dict(self):
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d):
        gate = cls()
        gate.__dict__.update(d or {})
        return gate
