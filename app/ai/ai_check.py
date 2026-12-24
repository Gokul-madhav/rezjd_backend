"""How much a resume reads as if an AI wrote it, 0 (a person) to 100 (a machine).

Half of the score is counted in code from habits that give model text away,
half is a model's reading of it. No tool can prove who wrote a text, and
commercial detectors disagree with each other, so this is a guide to which
lines to change and never a verdict.

    python -m app.ai.ai_check resume.pdf
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from statistics import mean, pstdev
from typing import Any, Optional

from app.ai.style import MOULD

TARGET = 30  # below this a resume reads as written by a person

_STOCK = re.compile(
    r"\b(?:leverag\w+|utili[sz]\w+|spearhead\w*|orchestrat\w+|champion\w*|foster\w*|harness\w*|seamless\w*|robust|"
    r"cutting-edge|state-of-the-art|innovative|comprehensive|dynamic|holistic|scalable|passionate|proven|"
    r"results-driven|detail-oriented|showcas\w+|demonstrat\w+|underscor\w+|streamlin\w+|actionable|end-to-end|"
    r"production-grade|driving|empower\w*|elevat\w+|impactful|synerg\w+|adept|proficient|expertise|hands-on)\b", re.I)
_TRIAD = re.compile(r"\b[\w/+.-]+(?: [\w/+.-]+){0,2}, [\w/+.-]+(?: [\w/+.-]+){0,2},? and [\w/+.-]+", re.I)
_SKIP = re.compile(r"@|https?:|^\W*$|\b(?:cgpa|b\.?tech|diploma)\b", re.I)


@dataclass
class AICheck:
    score: int
    signals: dict[str, int]
    model_score: Optional[int] = None
    lines: list[dict[str, str]] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.score < TARGET


def sentences(resume_text: str) -> list[str]:
    """The prose of a resume: bullets and summary sentences, wrapped lines joined."""
    out: list[str] = []
    for line in (resume_text or "").splitlines():
        text = line.strip()
        marked = re.match(r"[•●▪*–-]\s+", text)
        if marked:
            out.append(text[marked.end():])
        elif out and out[-1] and text and not re.search(r"[.!?]$", out[-1]) and not re.match(r"[A-Z][A-Z &]+$", text):
            out[-1] += " " + text
        else:
            out.append(text)
    parts = [s.strip() for text in out for s in re.split(r"(?<=[a-z0-9%)])\.\s+(?=[A-Z])", text)]
    return [s for s in parts if len(s.split()) >= 6 and not _SKIP.search(s) and s.count("|") < 2 and ": " not in s[:40]]


def signals(resume_text: str) -> dict[str, int]:
    """Each habit on a scale of 0 to 100."""
    lines = sentences(resume_text)
    if len(lines) < 3:
        return {}
    share = lambda pattern: sum(bool(pattern.search(s)) for s in lines) / len(lines)  # noqa: E731
    lengths = [len(s.split()) for s in lines]
    spread = pstdev(lengths) / mean(lengths)
    openers = [s.split()[0].lower() for s in lines]
    clip = lambda value: round(max(0.0, min(1.0, value)) * 100)  # noqa: E731
    return {
        "stock_words": clip(sum(len(_STOCK.findall(s)) for s in lines) / len(lines) / 0.6),
        "same_mould": clip((share(MOULD) - 0.1) / 0.5),
        "same_length": clip((0.45 - spread) / 0.3),
        "lists_of_three": clip((share(_TRIAD) - 0.1) / 0.5),
        "repeated_openers": clip((1 - len(set(openers)) / len(openers) - 0.2) / 0.5),
        "dashes": clip(sum(s.count("—") for s in lines) / len(lines) / 0.3),
    }


def lines_to_humanise(resume_text: str) -> list[str]:
    """What an editor should say another way, most telling first."""
    lines = sentences(resume_text)
    out = [f"stock wording, say it in plain words: {s}" for s in lines if _STOCK.search(s)][:4]
    # One line may keep the shape; the rest are turned round.
    out += [f"same sentence shape as other lines, say it another way with every fact kept: {s}"
            for s in [s for s in lines if MOULD.search(s)][1:]][:12]
    out += [f"neat list and no figure, say plainly what it does: {s}"
            for s in lines if _TRIAD.search(s) and not re.search(r"\d", s)][:5]
    if len(lines) >= 8 and signals(resume_text).get("same_length", 0) > 40:
        middle = sorted(len(s.split()) for s in lines)[len(lines) // 2]
        out.append(f"most lines run to about {middle} words: split a line that holds two facts into a short "
                   "line and a longer one, or drop filler words. Never drop a fact, a name or a number")
    return out


_WEIGHTS = {"stock_words": 0.35, "same_mould": 0.25, "same_length": 0.15, "lists_of_three": 0.10,
            "repeated_openers": 0.05, "dashes": 0.10}


def check_resume(resume_text: str, ctx: Optional[Any] = None) -> AICheck:
    from app.ai.engine import run_task

    found = signals(resume_text)
    counted = sum(found.get(name, 0) * weight for name, weight in _WEIGHTS.items())
    data = run_task("ai_writing_check", {
        "sentences": "\n".join(f"- {s}" for s in sentences(resume_text)) or resume_text}, ctx=ctx).data
    try:
        model = max(0, min(100, int(float(data.get("ai_score")))))
    except (TypeError, ValueError):
        model = None
    lines = [{"text": str(x.get("text") or "")[:400], "why": str(x.get("why") or "")[:300]}
             for x in data.get("lines") or [] if isinstance(x, dict) and x.get("text")][:10]
    score = counted if model is None else (counted + model) / 2
    return AICheck(score=round(score), signals=found, model_score=model, lines=lines)


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 2
    from app import config
    from app.ai.judge import _read

    config.DATABASE_URL = ""  # a check from the command line never touches the app's database
    result = check_resume(_read(argv[0]))
    print(f"Reads as AI-written: {result.score}% (target: below {TARGET}%)")
    print(f"  model {result.model_score}, " + ", ".join(f"{k} {v}" for k, v in result.signals.items()))
    for line in result.lines:
        print(f"- {line['text']}: {line['why']}")
    return 0 if result.passed else 1


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
