"""Auto Medical Coder — Streamlit demo (execute-plan §10 Phase 4).

Paste a clinical note → ranked ICD-10-CM suggestions with confidence and **highlighted evidence
spans** in the note. Every suggested code is a real catalogue code (RAG-constrained; no
hallucination), and every span round-trips through ``note[start:end] == quote`` — but these are
**suggestions for a human coder**, not an automatic coding decision.

Run:

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# make `src` importable when running streamlit directly (no editable install required)
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import streamlit as st

from auto_medical_coder.coder import code_result

SAMPLE = (
    "77 y/o male with heart failure with reduced ejection fraction (EF 32%). "
    "Complains of exertional dyspnea and bilateral leg edema. On furosemide and lisinopril. "
    "History of type 2 diabetes and hypertension."
)

# color palette for up to 6 distinct evidence highlights (cycled)
_HIGHLIGHTS = [
    "#ffe066",  # yellow
    "#b5e7a0",  # green
    "#a0c4ff",  # blue
    "#f6a6b2",  # pink
    "#cdb4db",  # purple
    "#ffd6a5",  # orange
]


def render_highlighted_note(note: str, suggestions) -> str:
    """Return note HTML with each suggestion's evidence span highlighted and labeled."""
    if not suggestions:
        return _escape(note)
    # build non-overlapping spans (first occurrence wins on overlap)
    spans: list[tuple[int, int, int]] = []
    for s in suggestions:
        ev = s.evidence
        if ev.start < 0 or ev.start >= ev.end:
            continue
        if any(not (ev.end <= a or ev.start >= b) for a, b, _ in spans):
            continue  # overlaps an existing highlight -> skip
        spans.append((ev.start, ev.end, s.rank - 1))
    spans.sort(key=lambda t: t[0])
    out: list[str] = []
    i = 0
    for start, end, idx in spans:
        out.append(_escape(note[i:start]))
        color = _HIGHLIGHTS[idx % len(_HIGHLIGHTS)]
        out.append(
            f'<span style="background:{color};padding:0 2px;border-radius:3px">{_escape(note[start:end])}</span>'
        )
        i = end
    out.append(_escape(note[i:]))
    return "".join(out)


def _escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def main() -> None:
    st.set_page_config(page_title="Auto Medical Coder", page_icon="🩺", layout="centered")
    st.title("Auto Medical Coder")
    st.caption(
        "Grounded ICD-10-CM coding assistant. Suggested codes are real catalogue codes "
        "(RAG-constrained) with verbatim evidence spans — **suggestions, not autocoding**."
    )

    note = st.text_area("Clinical note", value=SAMPLE, height=180, key="note")

    if st.button("Suggest codes", type="primary") and note.strip():
        with st.spinner("Retrieving and ranking ICD-10-CM codes…"):
            res = code_result(note)
            suggestions = res.suggestions

        # highlighted note
        st.subheader("Note with evidence")
        st.markdown(
            f'<div style="line-height:1.6;background:#fafafa;padding:12px;border-radius:8px;'
            f'border:1px solid #eee">{render_highlighted_note(note, suggestions)}</div>',
            unsafe_allow_html=True,
        )

        # ranked suggestions table
        st.subheader(f"Suggested codes ({len(suggestions)})")
        if not suggestions:
            st.info("No codes suggested for this note.")
        else:
            for s in suggestions:
                st.markdown(
                    f"**{s.rank}. `{s.code}`** — {s.description}  `confidence {s.confidence:.0%}`"
                )
                st.caption(
                    f'evidence: "{note[s.evidence.start : s.evidence.end]}" '
                    f"[{s.evidence.start}:{s.evidence.end}] — "
                    "confirm specificity before billing."
                )

        with st.expander("Raw JSON (CodingResult)"):
            st.json(res.model_dump())

    st.divider()
    st.caption(
        "Built with synthetic data (see `data/eval/notes.jsonl`). ICD-10-CM is public; "
        "ICD-10-AM would require an IHACPA licence in production. No real PHI."
    )


# streamlit runs this module as __main__; run the app when executed.
if __name__ == "__main__":
    main()
