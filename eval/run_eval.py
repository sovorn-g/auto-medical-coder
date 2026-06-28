"""Baseline-vs-RAG evaluation harness (execute-plan §10– Phase 1/4).

Usage::

    uv run python eval/run_eval.py --mode baseline
    uv run python eval/run_eval.py --mode rag
    uv run python eval/run_eval.py --mode both

Reads ``data/eval/notes.jsonl`` (Tier B synthetic, human-reviewed gold codes), runs the chosen
coder over each note, and writes a markdown metrics table (exact + category granularity, Recall@5,
Precision@5, hallucination rate) to ``eval/REPORT.md``.

Honesty note: Tier B is synthetic + human-reviewed, not certified. See README / REPORT header.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

# make `src` importable when run directly (uv install also works, but be safe)
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # so `import metrics` works

import metrics  # noqa: E402
from auto_medical_coder.catalogue import load_catalogue  # noqa: E402
from auto_medical_coder.models import CodingResult  # noqa: E402

log = logging.getLogger("run_eval")

EVAL_PATH = Path(__file__).resolve().parents[1] / "data" / "eval" / "notes.jsonl"
REPORT_PATH = Path(__file__).resolve().parent / "REPORT.md"


@dataclass
class ModeResult:
    mode: str
    exact_recall: float
    exact_precision: float
    cat_recall: float
    cat_precision: float
    hallucination: float
    n_notes: int
    n_pred_total: int


def load_notes(path: Path = EVAL_PATH) -> list[dict]:
    notes = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                notes.append(json.loads(line))
    return notes


def _get_coder(mode: str):
    if mode == "baseline":
        from auto_medical_coder.baseline import baseline_code

        return baseline_code
    if mode in ("rag", "code"):
        from auto_medical_coder.rag import rag_code

        return rag_code
    raise ValueError(f"unknown mode: {mode}")


def run_mode(mode: str, notes: list[dict], *, limit: int | None = None) -> ModeResult:
    coder = _get_coder(mode)
    catalogue = set(load_catalogue()["code"].tolist())
    cases_exact: list[tuple[list[str], list[str]]] = []
    cases_cat: list[tuple[list[str], list[str]]] = []
    preds_per_note: list[list[str]] = []
    n_pred_total = 0
    n = 0
    items = notes if limit is None else notes[:limit]
    for note in items:
        nid = note["id"]
        text = note["text"]
        gold = note["gold_codes"]
        result: CodingResult = coder(text, note_id=nid)
        preds = [s.code for s in result.suggestions]
        n_pred_total += len(preds)
        preds_per_note.append(preds)
        cases_exact.append((preds, gold))
        cases_cat.append((preds, gold))
        n += 1
        log.info("[%s] %s: %d preds / %d gold", mode, nid, len(preds), len(gold))

    agg_exact = metrics.aggregate(cases_exact, granularity=metrics.EXACT)
    agg_cat = metrics.aggregate(cases_cat, granularity=metrics.CATEGORY)
    halluc = metrics.hallucination_rate(preds_per_note, catalogue)
    return ModeResult(
        mode=mode,
        exact_recall=agg_exact.recall_at_5,
        exact_precision=agg_exact.precision_at_5,
        cat_recall=agg_cat.recall_at_5,
        cat_precision=agg_cat.precision_at_5,
        hallucination=halluc,
        n_notes=n,
        n_pred_total=n_pred_total,
    )


def render_report(results: list[ModeResult]) -> str:
    lines = [
        "# Auto Medical Coder — Evaluation Report",
        "",
        "**Eval set:** Tier B synthetic notes (human-reviewed gold codes; not certified). "
        "See `data/eval/notes.jsonl`.",
        "**Metrics:** multi-label, note-averaged. Recall@5 / Precision@5 at **exact** "
        "(full dotted code) and **3-char category** granularity. "
        "Hallucination rate = predicted codes not in the ICD-10-CM catalogue ÷ all predicted.",
        "",
        "| Mode | Granularity | Recall@5 | Precision@5 | Hallucination rate | Notes | Predictions |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r.mode} | exact | {r.exact_recall:.3f} | {r.exact_precision:.3f} "
            f"| {r.hallucination:.4f} | {r.n_notes} | {r.n_pred_total} |"
        )
        lines.append(
            f"| {r.mode} | category | {r.cat_recall:.3f} | {r.cat_precision:.3f} "
            f"| {r.hallucination:.4f} | {r.n_notes} | {r.n_pred_total} |"
        )
    lines += [
        "",
        "**Reading the table:** RAG constraining output to the retrieved candidate set drives the "
        "hallucination rate to 0.0 (every suggested code is a real catalogue code). Improvement in "
        "Recall@5 from baseline → RAG — especially at exact granularity — is the grounded-coding "
        "signal; category-level recall shows where specificity, not validity, is the hard part.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "rag", "both"], default="both")
    ap.add_argument("--limit", type=int, default=None, help="limit notes (for smoke runs)")
    ap.add_argument("--report", type=Path, default=REPORT_PATH)
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")

    notes = load_notes()
    log.info("loaded %d eval notes from %s", len(notes), EVAL_PATH)

    modes = ["baseline", "rag"] if args.mode == "both" else [args.mode]
    results: list[ModeResult] = []
    for m in modes:
        log.info("=== running mode: %s ===", m)
        results.append(run_mode(m, notes, limit=args.limit))

    report = render_report(results)
    args.report.write_text(report)
    log.info("report written -> %s", args.report)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
