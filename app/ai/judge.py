"""The judge: a deliberately tough recruiter for finished resumes.

It reads a finished resume next to the job description and the candidate's own
material (original resume + answers), and marks it out of 10. Two marks are
kept apart because only one of them can be improved by writing:

* ``score``  - how well the resume presents what this candidate really has.
* ``job_fit`` - how many of the job's must-haves the candidate really has. No
  wording can raise it honestly, so it is reported and never optimised.

The model only grades single criteria; the total is computed here. Any claim
the candidate's material does not support caps the score, so inventing content
can never win.

    python -m app.ai.judge resume.pdf job.txt [candidate_material.txt]
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

PASS_MARK = 8.0
UNSUPPORTED_CAP = 5.0

#: criterion -> weight. The weights add up to 1.
WEIGHTS = {
    "keywords": 0.25,
    "evidence": 0.25,
    "relevance": 0.20,
    "clarity": 0.15,
    "format": 0.15,
}


@dataclass
class Verdict:
    score: float
    job_fit: float
    criteria: dict[str, float]
    problems: list[dict[str, Any]] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    missing_requirements: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.score > PASS_MARK and not self.unsupported

    def fixable_faults(self) -> list[str]:
        """What an editor can correct with the candidate's own facts. Layout is not decided here."""
        return [f"unsupported claim, take it out: {claim}" for claim in self.unsupported] + [
            _fault(p) for p in self.problems if p.get("fixable") is not False and p.get("criterion") != "format"]


def _fault(problem: dict[str, Any]) -> str:
    return (f'{str(problem.get("quote") or "")[:300]} | {str(problem.get("problem") or "")[:300]} '
            f'| proposed fix: {str(problem.get("fix") or "")[:400]}').replace("\n", " ")


def _mark(value: Any) -> float:
    try:
        return max(0.0, min(10.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _strings(value: Any) -> list[str]:
    return [str(v).strip()[:400] for v in value if str(v).strip()][:12] if isinstance(value, list) else []


def _stated(claim: str, material: str) -> bool:
    """One single sentence or bullet of the material says all of this claim.

    Models sometimes report a fact as unsupported that is there word for word.
    Two facts merged into a new one ("X and Y for 500 users") still count
    against the resume, because no one sentence holds them together.
    """
    from app.ai.fact_check import _numbers
    from app.ai.style import _stems

    words, numbers = _stems(claim), _numbers(claim)
    joined = re.sub(r"\n(?!\s*(?:[-•*–]|[QA]:|\n))", " ", material)
    return bool(words) and any(
        numbers <= _numbers(part) and len(words & _stems(part)) >= 0.85 * len(words)
        for part in re.split(r"\n|;|(?<=[a-z)%])\.\s", joined))


def verdict_from(data: dict[str, Any], candidate_material: str = "") -> Verdict:
    marks = data.get("marks") if isinstance(data.get("marks"), dict) else {}
    criteria = {name: _mark(marks.get(name)) for name in WEIGHTS}
    unsupported = [c for c in _strings(data.get("unsupported_claims")) if not _stated(c, candidate_material)]
    score = sum(criteria[name] * weight for name, weight in WEIGHTS.items())
    if unsupported:
        score = min(score, UNSUPPORTED_CAP)
    return Verdict(
        score=round(score, 1), job_fit=round(_mark(data.get("job_fit")), 1), criteria=criteria,
        problems=[p for p in data.get("problems") or [] if isinstance(p, dict)][:12],
        unsupported=unsupported, missing_requirements=_strings(data.get("missing_requirements")),
    )


def judge_resume(final_resume: str, jd_text: str, candidate_material: str = "", ctx: Optional[Any] = None) -> Verdict:
    from app.ai.engine import run_task

    result = run_task("resume_judge", {
        "final_resume": final_resume,
        "job_description": jd_text,
        "candidate_material": candidate_material or "Not provided. Do not report unsupported claims.",
    }, ctx=ctx, use_cache=False)
    return verdict_from(result.data, candidate_material)


def _read(path: str) -> str:
    from app.services.extractor import extract_text

    with open(path, "rb") as handle:
        raw = handle.read()
    return extract_text(raw, path) if path.lower().endswith((".pdf", ".docx")) else raw.decode("utf-8")


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3):
        print(__doc__)
        return 2
    from app import config

    config.DATABASE_URL = ""  # a check from the command line never touches the app's database
    verdict = judge_resume(*(_read(path) for path in argv))
    print(f"Score {verdict.score}/10 ({'pass' if verdict.passed else 'fail'}, pass mark: above {PASS_MARK})")
    print(f"Job fit {verdict.job_fit}/10")
    print("  " + ", ".join(f"{name} {mark:g}" for name, mark in verdict.criteria.items()))
    for problem in verdict.problems:
        print(f"- [{problem.get('criterion')}] {problem.get('quote')}: {problem.get('problem')} Fix: {problem.get('fix')}")
    for label, items in (("Unsupported", verdict.unsupported), ("Not met", verdict.missing_requirements)):
        for item in items:
            print(f"- {label}: {item}")
    return 0 if verdict.passed else 1


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
