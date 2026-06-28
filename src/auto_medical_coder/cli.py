"""``code-note`` CLI entrypoint (execute-plan §10 Phase 4).

Reads a note from a file path (arg) or stdin, prints ranked ICD-10-CM suggestions with confidence
and an evidence span, e.g.:

    uv run code-note sample.txt
    echo "type 2 diabetes, on metformin" | uv run code-note

Output is plain text by default; ``--json`` emits the ``CodingResult`` JSON model. Suggestions are
explicitly framed as human-in-the-loop, not autocoding.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from auto_medical_coder.coder import code_result


def _read_note(args) -> str:
    if args.note_file:
        return Path(args.note_file).read_text()
    return sys.stdin.read()


def _print_text(note: str, res) -> None:
    note_id = res.note_id
    print(
        f"# Coding suggestions{' for ' + note_id if note_id else ''}: {len(res.suggestions)} codes"
    )
    if not res.suggestions:
        print("  (no codes suggested)")
    for s in res.suggestions:
        print()
        print(f"  {s.rank}. {s.code}  ({s.confidence:.0%})")
        print(f"     {s.description}")
        span = note[s.evidence.start : s.evidence.end]
        ctx = f'"{span}"'
        print(f"     evidence: {ctx}  [{s.evidence.start}:{s.evidence.end}]")
    print()
    print("These are suggestions for a human coder, not an automatic coding decision.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="code-note", description="Grounded ICD-10-CM coding assistant"
    )
    ap.add_argument("note_file", nargs="?", help="path to a note; reads stdin if omitted")
    ap.add_argument("--id", dest="note_id", default=None, help="optional note id")
    ap.add_argument("--json", action="store_true", help="emit CodingResult JSON instead of text")
    args = ap.parse_args(argv)

    note = _read_note(args)
    if not note.strip():
        print("error: empty note", file=sys.stderr)
        return 2

    res = code_result(note, note_id=args.note_id)
    if args.json:
        print(json.dumps(res.model_dump(), ensure_ascii=False, indent=2))
    else:
        _print_text(note, res)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
