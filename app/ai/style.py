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
- Write like someone good at this job describing their own work: plain verb first, then the thing, then the result.
- Plain verbs that fit the field: built, wrote, cut, tested, trained, ran, set up, treated, filed, sold, taught, audited.
- Never use: leveraged, utilized, spearheaded, orchestrated, championed, fostered, harnessed,
  seamless, robust, cutting-edge, state-of-the-art, innovative, comprehensive, dynamic, holistic,
  scalable solutions, passionate, proven track record, showcasing, demonstrating, underscoring.
- No em dashes, no semicolons, no "resulting in improved efficiency" style endings. End on a fact.
- One idea per bullet, 6 to 26 words. Vary the verbs: no two bullets of one entry start with the same one.
- It must sound like a person, not a generator. Mix short blunt lines (6 to 10 words) with longer ones. Do not
  build two lines in a row the same way. At most one bullet in four may end in ", doing X" or "by doing X":
  say it as "and" or "so", or put the work first and the number last ("Added a cache; pages now load in 1 s"
  becomes "Added a cache and got page loads down to 1 s").
- No neat groups of three unless the facts really are three. Keep the candidate's own specific words, tool names
  and odd details: they are what makes it theirs.
- Never open with "Covers", "Experience includes", "Skilled in", "Hands-on with" or "Experienced in"."""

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


_IRREGULAR = {"run": "Ran", "write": "Wrote", "build": "Built", "make": "Made", "keep": "Kept", "lead": "Led", "teach": "Taught",
              "hold": "Held", "sell": "Sold", "set": "Set", "cut": "Cut", "file": "Filed", "prepare": "Prepared", "process": "Processed",
              "manage": "Managed", "maintain": "Maintained", "handle": "Handled", "create": "Created", "develop": "Developed",
              "design": "Designed", "organise": "Organised", "organize": "Organized", "check": "Checked", "test": "Tested",
              "track": "Tracked", "plan": "Planned", "report": "Reported", "help": "Helped", "assist": "Assisted",
              "support": "Supported", "monitor": "Monitored", "deploy": "Deployed", "reconcile": "Reconciled", "review": "Reviewed"}


# "Processes invoices" too; words that are also plural nouns ("Reports", "Tests") stay.
_IRREGULAR.update({re.sub(r"(?<=[sh])$", "e", base) + "s": past for base, past in list(_IRREGULAR.items())
                   if base not in {"set", "cut", "test", "plan", "report", "design", "track", "review", "support", "lead", "check"}})


def past_tense(text: str) -> str:
    """"Run the pages" -> "Ran the pages": one tense in all bullets."""
    def line(value: str) -> str:
        first, space, rest = value.partition(" ")
        return _IRREGULAR.get(first.lower(), first) + space + rest if first[:1].isupper() else value
    return "\n".join(line(value) for value in text.splitlines())


def is_not_resume_text(text: str) -> bool:
    """First-person remarks and "I have not used X" notes never belong in a resume."""
    return bool(_NOT_RESUME_TEXT.search(text or "") or re.search(r"\bI [a-z]", text or ""))


def _all_numbers(text: str) -> set[str]:
    words = {_NUMBER_WORDS[w] for w in re.findall(r"[a-z]+", (text or "").lower()) if w in _NUMBER_WORDS}
    return _numbers(text) | words


WEAK_START = re.compile(
    r"\s*(?:responsible for|worked (?:on|with)|helped|assisted|handl(?:ed|ing)|involved in|participated in|did|made|"
    r"part of|tasked with|duties)\b", re.I)


# "Achieved X, by building Y": the sentence shape model text falls back on.
MOULD = re.compile(r",\s+(?:thereby\s+|by\s+|via\s+|while\s+)?[a-z]+ing\b", re.I)


_NAMED = re.compile(r"(?<![.!?] )(?<!^)\b(?:[A-Z][\w+#.-]*\w|\w*[a-z][A-Z]\w*)")


def loses_facts(original: str, suggested: str) -> bool:
    """A shorter line is only better when it still says everything that was true."""
    if _all_numbers(original) - _all_numbers(suggested):
        return True
    if len(original.split()) < 8:
        return False
    kept = _stems(suggested) | _stems("made every actionable achieved targeted successfully various effectively")
    named = set().union(*(_stems(name) for name in _NAMED.findall(original)), set())
    if named - kept - _GENERIC:
        return True
    lost = _stems(original) - kept - _GENERIC
    return len(lost) >= 4 or len(lost) >= 3 and len(lost) > 0.3 * len(_stems(original))


def rewrite_problem(original: str, suggested: str, *, jd_text: str, answers: str,
                    weak_opener: bool = False) -> Optional[str]:
    """Why a rewrite should not be shown, or None when it earns its place."""
    if _all_numbers(original) - _all_numbers(suggested):
        return "drops a number"
    if loses_facts(original, suggested):
        return "drops a fact"
    new = _stems(suggested) - _stems(original) - _GENERIC
    if len(new & (_stems(answers) - _stems(original))) >= 2:
        return None  # brings in something the candidate told us
    had = {s.casefold() for s in extract_skills(original, limit=60)}
    wanted = {s.casefold() for s in extract_skills(jd_text, limit=80)}
    if {s.casefold() for s in extract_skills(suggested, limit=60)} & wanted - had:
        return None
    if len(new & _stems(jd_text)) >= 2:
        return None
    if weak_opener and not WEAK_START.match(suggested):
        return None  # "Responsible for X", "Worked on X" now says what was done
    if len([line for line in suggested.splitlines() if line.strip()]) > 1:
        return None  # two facts that shared one bullet are now apart
    if MOULD.search(original) and not MOULD.search(suggested):
        return None  # "Achieved X, by building Y" in every bullet reads like a template
    before, after = len(original.split()), len(suggested.split())
    if before >= 12 and after <= 0.75 * before:
        return None  # a long line made clearly shorter
    return "only swaps words"


_FIELD = re.compile(r"\s+(?:in|for|within|across)\s+(?:the\s+|an?\s+)?([^,.;:]+)(?=[,.;:]|$)")


def drop_borrowed_field(summary: str, source: str, jd_text: str) -> str:
    """"Junior data analyst in food delivery operations" when only the job post
    mentions food delivery: the employer's field is not the candidate's."""
    known, asked = _stems(source), _stems(jd_text)

    def cut(match: re.Match[str]) -> str:
        words = _stems(match.group(1)) - _GENERIC
        borrowed = (words & asked) - known
        return "" if len(borrowed) >= 2 and not words & known or words and borrowed == words else match.group(0)

    return _FIELD.sub(cut, summary)


def borrowed_phrases(text: str, source: str, jd_text: str) -> list[str]:
    """Phrases copied from the job post that nothing of the candidate's supports ("consumer brand", "work with
    design and sales teams on launches")."""
    def words(value: str) -> list[str]:
        return re.findall(r"[a-z0-9+#/]+", value.lower())

    asked, own = " ".join(words(jd_text)), " ".join(words(source))
    known, wanted, said = _stems(source), _stems(jd_text), words(text)
    found = []
    for n in range(len(said) - 1):
        four = " ".join(said[n:n + 4])
        if n + 4 <= len(said) and len(_stems(four) - _GENERIC) >= 2 and _stems(four) - _GENERIC - known and f" {four} " in f" {asked} " and f" {four} " not in f" {own} ":
            found.append(four)
            continue
        pair = [_stems(w) for w in said[n:n + 2]]
        if all(p and p <= wanted and not p & known and not p & _GENERIC for p in pair):
            found.append(" ".join(said[n:n + 2]))
    return found


def is_padding(suggested: str, source: str) -> bool:
    """A line without a number that adds several words the candidate never used.

    "Did documentation" -> "Completed documentation in accordance with hospital
    protocols" reads better and says something nobody told us.
    """
    if _numbers(suggested):
        return False
    words = _stems(suggested)
    new = words - _stems(source) - _GENERIC
    return len(new) >= 2 and len(new) >= 0.25 * len(words)


_WEAK_QUESTION = re.compile(
    r"^(?:can|could) you (?:please )?(?:describe|explain|discuss|elaborate|tell)|^(?:please )?(?:describe|explain|elaborate)\b"
    r"|what experience do you have|describe your experience"
    # Counts no recruiter reads.
    r"|how many (?:\w+ ){0,2}(?:charts?|visuals?|dashboards?|quer(?:y|ies)|joins?|endpoints?|topics|entries|formulas?|topics or queues)\b", re.I)


def weak_question(text: str) -> bool:
    """An essay prompt, a count nobody needs, or the job's tool list read back."""
    named = re.findall(r"(?<!^)(?<![.?!] )\b[A-Z][\w+#.-]*", text)
    listed = max((len(run.split(",")) for run in re.findall(r"(?:\b[A-Z][\w+#./-]*(?: [A-Z]\w*)?, (?:or |and )?){2,}[A-Z]\w*", text)), default=0)
    return bool(_WEAK_QUESTION.search(text)) or listed > 3 or len(named) > 8 or len(text.split()) > 45


def plain_question(text: str) -> str:
    """No notes to the form in the question itself."""
    return re.sub(r"\s*\((?:optional|if any)\)\s*$|\s*Pick (?:the )?one[^.?!]*[.?!]\s*$", "", re.sub(r"\s*—\s*", ": ", text), flags=re.I).strip()


def same_question(a: str, b: str) -> bool:
    first, second = _stems(a), _stems(b)
    return len(first & second) >= 0.7 * max(1, min(len(first), len(second)))


def is_skill_list(text: str) -> bool:
    """"Redis Streams, Grafana": names only, so it belongs in the skills section."""
    parts = [p.strip() for p in (text or "").split(",")]
    return all(p and len(p.split()) <= 3 for p in parts) and not text.rstrip().endswith(".")


def is_backed(skill: str, source: str) -> bool:
    """A skill counts when the material names it, or has its words close together.

    "Reranked the results with a cross-encoder" proves "cross-encoder
    reranking". Words from two unrelated facts do not make a new skill.
    """
    name, words = skill.strip(" .").lower(), _stems(skill)
    if name in (source or "").lower():
        return True
    found = [_stems(w) & words for w in re.findall(r"[\w+#./-]+", source or "")]
    need = max(1, -(-len(words) // 2)) if len(words) != 2 else 2
    return bool(words) and any(
        len(set().union(*found[i:i + 9])) >= need for i in range(len(found)) if found[i])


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
