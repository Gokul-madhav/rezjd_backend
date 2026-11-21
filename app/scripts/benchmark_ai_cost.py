"""Measure AI calls, tokens, cost and latency for one resume flow.

Runs the complete flow (analysis -> questions -> suggestions -> LaTeX + scores)
against the real provider and reports what the API itself returned as token
usage. Costs are estimates: reported tokens x the configured price table.

    python -m app.scripts.benchmark_ai_cost                      # current pipeline
    python -m app.scripts.benchmark_ai_cost --legacy old_gpt.py  # + side-by-side with a
                                                                 #   previous gpt_service.py

This makes real, billable API calls (a few cents per run) with the synthetic
resume in ``tests/sample_docs.py``. It never reads or writes the database.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

# The benchmark must not touch any database (usage rows, cache).
os.environ["DATABASE_URL"] = ""

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.ai import engine, pricing  # noqa: E402
from app.ai.engine import AIContext  # noqa: E402
from app.models import QAPair  # noqa: E402
from app.services import gpt_service  # noqa: E402
from tests import sample_docs  # noqa: E402

RESUME, JD = sample_docs.RESUME, sample_docs.JD

ANSWER = (
    "I containerised our FastAPI services with Docker and wrote the GitHub Actions pipeline "
    "that builds and tests them. I have not used Kubernetes or AWS at work; I followed an "
    "online course and deployed a small demo to a local cluster. The disease-detection model "
    "was a team project with two other engineers; I wrote the data loading and evaluation code."
)


class Recorder:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def add(self, task: str, model: str, usage, seconds: float) -> None:
        cost = pricing.estimate_cost(model, usage.input_tokens, usage.output_tokens, usage.cached_tokens)
        self.calls.append({
            "task": task, "model": model, "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens, "cached_tokens": usage.cached_tokens,
            "estimated_cost_usd": float(cost) if cost is not None else None,
            "seconds": round(seconds, 2),
        })

    def summary(self) -> dict:
        priced = [c["estimated_cost_usd"] for c in self.calls if c["estimated_cost_usd"] is not None]
        return {
            "model_calls": len(self.calls),
            "input_tokens": sum(c["input_tokens"] for c in self.calls),
            "output_tokens": sum(c["output_tokens"] for c in self.calls),
            "estimated_cost_usd": round(sum(priced), 6),
            "unpriced_calls": len(self.calls) - len(priced),
            "model_seconds": round(sum(c["seconds"] for c in self.calls), 2),
            "calls": self.calls,
        }


def run_current(overrides: dict | None = None, dump_dir: str | None = None) -> dict:
    overrides = overrides or {}
    recorder = Recorder()
    real = engine._openai_transport
    current = {"task": "?"}

    def transport(model, system, user, params):
        started = time.perf_counter()
        text, usage, finish = real(model, system, user, params)
        recorder.add(current["task"], model, usage, time.perf_counter() - started)
        return text, usage, finish

    original_run = engine.run_task

    def tracking_run(workflow_key, *args, **kwargs):
        current["task"] = workflow_key
        if workflow_key in overrides:
            kwargs["model_override"] = overrides[workflow_key]
        return original_run(workflow_key, *args, **kwargs)

    engine.set_transport_for_tests(transport)
    gpt_service.run_task = tracking_run
    ctx = AIContext(uid=None, workflow_id="benchmark")
    wall = time.perf_counter()
    try:
        analysis = gpt_service.analyze_resume_jd(RESUME, JD, False, ctx)
        questions = gpt_service.generate_questions(analysis.gaps, RESUME, JD, ctx)
        pairs = [QAPair(question=q, answer=ANSWER) for q in questions.questions]
        suggestions = gpt_service.generate_suggestions(RESUME, JD, pairs, ctx)
        accepted = [s.model_copy(update={"status": "accepted"}) for s in suggestions.suggestions
                    if s.validation.status == "verified"]
        latex = gpt_service.generate_latex_resume(RESUME, accepted, "professional", None, ctx)
        scores = gpt_service.calculate_updated_scores(RESUME, JD, accepted, analysis.breakdown, ctx)
    finally:
        engine.set_transport_for_tests(None)
        gpt_service.run_task = original_run
    if dump_dir:
        folder = Path(dump_dir)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "resume.tex").write_text(latex, encoding="utf-8")
        (folder / "suggestions.json").write_text(
            json.dumps([s.model_dump() for s in suggestions.suggestions], indent=2), encoding="utf-8")
        (folder / "analysis.json").write_text(analysis.model_dump_json(indent=2), encoding="utf-8")
        (folder / "questions.json").write_text(questions.model_dump_json(indent=2), encoding="utf-8")
    out = recorder.summary()
    out.update(
        wall_seconds=round(time.perf_counter() - wall, 2),
        quality={
            "ats_score": analysis.ats_score, "match_score": analysis.match_score,
            "gaps": len(analysis.gaps), "questions": len(questions.questions),
            "suggestions": len(suggestions.suggestions),
            "suggestions_verified": len(accepted),
            "suggestions_flagged": len(suggestions.suggestions) - len(accepted),
            "suggestion_types": sorted({s.type for s in suggestions.suggestions}),
            "latex_chars": len(latex), "latex_has_document": "\\end{document}" in latex,
            "latex_unsupported_statements": gpt_service.resume_integrity_warnings(latex, RESUME, accepted),
            **scores,
        },
    )
    return out


def run_legacy(path: str) -> dict:
    spec = importlib.util.spec_from_file_location("legacy_gpt_service", path)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    recorder = Recorder()
    client = gpt_service._get_client()

    def chat(system: str, user: str, model: str, temperature: float = 0.3) -> str:
        started = time.perf_counter()
        response = client.chat.completions.create(
            model=model, temperature=temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        raw = response.usage
        details = getattr(raw, "prompt_tokens_details", None)
        usage = engine.Usage(raw.prompt_tokens, raw.completion_tokens,
                             int(getattr(details, "cached_tokens", 0) or 0))
        recorder.add(sys._getframe(1).f_code.co_name, model, usage, time.perf_counter() - started)
        return (response.choices[0].message.content or "").strip()

    legacy._chat = chat
    wall = time.perf_counter()
    analysis = legacy.analyze_resume_jd(RESUME, JD, False)
    questions = legacy.generate_questions(analysis.gaps[:20], RESUME, JD)
    pairs = [QAPair(question=q, answer=ANSWER) for q in questions.questions]
    suggestions = legacy.generate_suggestions(RESUME, JD, pairs)
    accepted = suggestions.suggestions
    latex = legacy.generate_latex_resume(RESUME, accepted, "professional", None)
    scores = legacy.calculate_updated_scores(RESUME, JD, accepted)
    out = recorder.summary()
    out.update(
        wall_seconds=round(time.perf_counter() - wall, 2),
        quality={
            "ats_score": analysis.ats_score, "match_score": analysis.match_score,
            "gaps": len(analysis.gaps), "questions": len(questions.questions),
            "suggestions": len(suggestions.suggestions),
            "latex_chars": len(latex), "latex_has_document": "\\end{document}" in latex,
            **scores,
        },
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--legacy", help="Path to a previous gpt_service.py to compare against.")
    parser.add_argument("--out", help="Write the full JSON report to this file.")
    parser.add_argument("--override", action="append", default=[], metavar="WORKFLOW=MODEL",
                        help="Route one workflow to another model for this run (repeatable).")
    parser.add_argument("--case", choices=["engineer", "marketing"], default="engineer",
                        help="Which synthetic resume/job pair to run.")
    parser.add_argument("--dump", help="Write the generated LaTeX, suggestions and analysis to this folder.")
    args = parser.parse_args()

    global RESUME, JD, ANSWER
    if args.case == "marketing":
        RESUME, JD, ANSWER = (sample_docs.RESUME_MARKETING, sample_docs.JD_MARKETING,
                              sample_docs.ANSWER_MARKETING)
    report: dict = {"case": args.case, "cost_basis": "estimated: provider-reported tokens x configured list price (USD)",
                    "pricing_per_million_usd": pricing.pricing_table()}
    if args.legacy:
        print("Running previous pipeline...", flush=True)
        report["previous"] = run_legacy(args.legacy)
    print("Running current pipeline...", flush=True)
    overrides = dict(item.split("=", 1) for item in args.override)
    report["overrides"] = overrides
    report["current"] = run_current(overrides, args.dump)

    for name in ("previous", "current"):
        if name not in report:
            continue
        data = report[name]
        print(f"\n== {name} ==")
        for call in data["calls"]:
            print(f"  {call['task']:<28} {call['model']:<14} in={call['input_tokens']:>6} "
                  f"out={call['output_tokens']:>5} ${call['estimated_cost_usd']} {call['seconds']}s")
        print(f"  calls={data['model_calls']} in={data['input_tokens']} out={data['output_tokens']} "
              f"cost=${data['estimated_cost_usd']} model_time={data['model_seconds']}s "
              f"wall={data['wall_seconds']}s")
        print("  quality:", json.dumps(data["quality"]))
    if "previous" in report and report["previous"]["estimated_cost_usd"]:
        before, after = report["previous"]["estimated_cost_usd"], report["current"]["estimated_cost_usd"]
        print(f"\nEstimated cost change for this case: ${before} -> ${after} "
              f"({(1 - after / before) * 100:.1f}% lower)")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("Report written to", args.out)


if __name__ == "__main__":
    main()
