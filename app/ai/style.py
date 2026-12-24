"""Wording rules for model-written resume text, enforced in code.

Prompts ask for plain wording; models still drift into the stock phrases that
recruiters recognise as AI-written. ``polish`` fixes what can be fixed safely
and ``rewrite_problem`` drops rewrites that change words without improving them.
"""
from __future__ import annotations

import re
from typing import Optional

from app.ai.fact_check import _content_words, _numbers, _stem
from app.services.jobs.skills_vocab import extract_skills

# Included in every prompt that writes resume text.
STYLE_RULES = """WRITING STYLE
- Write like an engineer describing their own work: plain verb first, then the thing, then the result.
- Plain verbs: built, wrote, added, cut, moved, tested, designed, trained, fixed, ran, set up.
- Never use: leveraged, utilized, spearheaded, orchestrated, championed, fostered, harnessed,
  seamless, robust, cutting-edge, state-of-the-art, innovative, comprehensive, dynamic, holistic,
  scalable solutions, passionate, proven track record, showcasing, demonstrating, underscoring.
- No em dashes, no semicolons, no "resulting in improved efficiency" style endings. End on a fact.
- One sentence, 12 to 28 words. Do not start every line with the same verb."""

_SWAPS = [(re.compile(rf"\b{pattern}\b", re.I), new) for pattern, new in (
    (r"leverag(?:ed|es)", "used"), (r"leveraging", "using"), (r"leverage", "use"),
    (r"utili[sz](?:ed|es)", "used"), (r"utili[sz]ing", "using"), (r"utili[sz]e", "use"),
    (r"utili[sz]ation", "use"), (r"harness(?:ed|es)", "used"), (r"harnessing", "using"),
    (r"spearheaded", "led"), (r"spearheading", "leading"), (r"orchestrated", "ran"),
    (r"championed", "pushed for"), (r"facilitated", "supported"), (r"in order to", "to"),
    (r"a (?:wide|broad|diverse) (?:range|array|variety) of", "several"), (r"plethora of", "many"),
)]
_EMPTY_WORDS = re.compile(
    r"\b(?:seamless(?:ly)?|robust(?:ly)?|cutting-edge|state-of-the-art|innovative|comprehensive|dynamic(?:ally)?|"
    r"holistic|meticulous(?:ly)?|effortless(?:ly)?|groundbreaking|world-class|highly|successfully|effectively)\s+", re.I)
_TAIL = re.compile(
    r",\s*(?:thereby\s+|thus\s+|while\s+)?(showcasing|demonstrating|highlighting|underscoring|reflecting|"
    r"ensuring|enhancing|fostering|driving|enabling|resulting in|leading to|improving|facilitating|supporting)\b([^.;]*)", re.I)
_ALWAYS_CUT = {"showcasing", "demonstrating", "highlighting", "underscoring", "reflecting", "fostering"}
_NOT_RESUME_TEXT = re.compile(
    r"\b(?:have not|haven't|has not|not used|never used|no (?:direct |prior |hands-on )?experience|although|"
    r"while i|i am|i have|my)\b|^\s*(?:added )?note\b", re.I)
_NUMBER_WORDS = {"two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
                 "eight": "8", "nine": "9", "ten": "10"}
# Words that never make a rewrite better on their own.
def _root(word: str) -> str:
    word = _stem(word.rstrip("."))
    return word[:-2] if word.endswith("es") and len(word) >= 5 else word.rstrip("e")


_GENERIC = {_root(w) for w in (
    "built build building developed developing created implemented implementing designed designing delivered "
    "achieved applied engineered integrated integrating provided providing supported supporting enabled "
    "enabling improved performed conducted executed established produced time platform system solution "
    "solutions subjects framework frameworks based various performance work experience application applications"
).split()}


def _stems(text: Optional[str]) -> set[str]:
    return {_root(w) for w in _content_words(text or "")}


def polish(text: str, source: str = "") -> str:
    """Replace stock AI wording. Words the user wrote themselves are kept."""
    out, own = (text or "").strip(), (source or "").lower()

    def swap(new: str):
        def _do(match: re.Match[str]) -> str:
            if match.group(0).lower().strip() in own:
                return match.group(0)
            return new[:1].upper() + new[1:] if new and match.group(0)[:1].isupper() else new
        return _do

    for pattern, new in _SWAPS:
        out = pattern.sub(swap(new), out)
    capital = out[:1].isupper()
    out = _EMPTY_WORDS.sub(swap(""), out)

    def cut_tail(match: re.Match[str]) -> str:
        # Endings like ", ensuring reliability" go unless the user's own
        # material backs them up.
        clause = _stems(match.group(2))
        backed = clause and len(clause & _stems(source)) / len(clause) >= 0.6
        return match.group(0) if backed and match.group(1).lower() not in _ALWAYS_CUT else ""

    out = _TAIL.sub(cut_tail, out)
    out = re.sub(r"(?<=[^\s\d])\s*—\s*|\s+[–-]\s+(?=[a-z])", ", ", out)
    if out != (text or "").strip():  # a removed adjective can leave "a API" / "an pipeline"
        out = re.sub(r"\b([Aa])n (?=[bcdfgjklmnpqrstvwxyz][a-z])", r"\1 ", out)
        out = re.sub(r"\b([Aa]) (?=[aeio]|API|A[A-Z]|LLM)(?!one\b|once\b)", r"\1n ", out)
    out = re.sub(r"\s{2,}", " ", out).strip(" ,")
    return out[:1].upper() + out[1:] if capital else out


def is_not_resume_text(text: str) -> bool:
    """First-person remarks and "I have not used X" notes never belong in a resume."""
    return bool(_NOT_RESUME_TEXT.search(text or ""))


def _all_numbers(text: str) -> set[str]:
    words = {_NUMBER_WORDS[w] for w in re.findall(r"[a-z]+", (text or "").lower()) if w in _NUMBER_WORDS}
    return _numbers(text) | words


def rewrite_problem(original: str, suggested: str, *, jd_text: str, answers: str,
                    weak_opener: bool = False) -> Optional[str]:
    """Why a rewrite should not be shown, or None when it earns its place."""
    if _all_numbers(original) - _all_numbers(suggested):
        return "drops a number"
    new = _stems(suggested) - _stems(original) - _GENERIC
    if len(new & (_stems(answers) - _stems(original))) >= 2:
        return None  # brings in something the candidate told us
    had = {s.casefold() for s in extract_skills(original, limit=60)}
    wanted = {s.casefold() for s in extract_skills(jd_text, limit=80)}
    if {s.casefold() for s in extract_skills(suggested, limit=60)} & wanted - had:
        return None
    if len(new & _stems(jd_text)) >= 2:
        return None
    if weak_opener and not (_numbers(original) or re.search(r"\b(?:by|via|using)\b", original, re.I)):
        return None  # "Worked on X" with nothing else to say how or what came of it
    before, after = len(original.split()), len(suggested.split())
    if before > 30 and after <= 0.8 * before:
        return None  # a long line made clearly shorter
    return "only swaps words"


def is_skill_list(text: str) -> bool:
    """"Redis Streams, Grafana": names only, so it belongs in the skills section."""
    parts = [p.strip() for p in (text or "").split(",")]
    return all(p and len(p.split()) <= 3 for p in parts) and not text.rstrip().endswith(".")


_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+|\bbut\b", re.I)
_DENIAL = re.compile(
    r"^\s*(?:no|nope|never|neither|none|nothing|not yet|not really|n/?a|nil)\b"
    r"|\b(?:i|we)\s+(?:have|had|did|do|am|was)?\s*(?:not|never)\b"
    r"|\b(?:haven't|havent|hasn't|didn't|didnt|don't|dont)\s+(?:used?|worked|work|done|built|had|have|know|any)\b", re.I)


def stated_facts(answer: str) -> str:
    """The part of an answer that says what the candidate did.

    "No Kafka. I used Redis Streams." -> "I used Redis Streams." Without this,
    a tool the user says they never used would count as evidence for it.
    """
    parts = [p.strip(" ,;") for p in _SENTENCE.split(answer or "") if p and p.strip(" ,;.")]
    return " ".join(p for p in parts if not _DENIAL.search(p))
