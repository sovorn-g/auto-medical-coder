# Auto Medical Coder — Execution Plan

> **Tier:** 🟢 Small · **Est. effort:** 2–3 days · **Status:** 🟡 Ready for build
> **Reuses:** `clinical_core` (LLM wrapper, FHIR models) — *optional, see §9 fallback* · **Feeds into:** B1, B2

---

## 0. How to use this document (agent instructions)
This is an executable handoff spec. A coding agent should be able to build the whole project from
this file without further input.
- **Decisions in §2 are settled** — do not re-open them; build to them.
- Build **phase by phase**; each phase has a **Deliverable** and a **machine-checkable Acceptance**
  (a `pytest` test or a CLI command that must pass) before moving on.
- Honour the **data contracts in §7** exactly — they are the integration surface for B1/B2.
- Never download or commit licensed data or real PHI. Synthetic-first (see §5).

---

## 1. Overview
Given a clinical note, suggest the appropriate **ICD-10-CM** diagnosis codes, each with a **confidence
score** and the **evidence span** in the note that justifies it. A RAG layer retrieves real codes from
the catalogue and the LLM **selects/ranks only from the retrieved set**, so suggested codes are always
valid catalogue codes.

**The real story (frame the README this way):** the headline is *not* "zero invented codes" — that is
a trivial consequence of constraining output to the catalogue. The headline is **retrieval recall and
honest eval**: did the right code reach the candidate set, and how does grounded coding compare to a
naive baseline on a real labelled set (exact-code *and* category-level accuracy). Grounding eliminating
invented codes is the supporting point, not the punchline.

## 2. Resolved decisions (settled — build to these)
| # | Decision | Choice | Rationale |
|---|---|---|---|
| D1 | Code system | **ICD-10-CM** (US, free, redistributable descriptions) | §1 vs §5 previously conflicted. ICD-10-AM (AU/NZ) is **licensed via IHACPA — not downloadable by an agent.** Build on CM; note AM as a "production would license this" caveat. |
| D2 | Vector store | **Chroma** (persistent, local) | Simplest local persistence; no server. |
| D3 | Embeddings | **`sentence-transformers/all-MiniLM-L6-v2`** (local, free, deterministic) | Anthropic has no embedding API; ~74k codes embed locally in minutes at zero cost. |
| D4 | LLM | **Claude `claude-sonnet-4-6`** (configurable via `MODEL` env) | Selection/ranking is well within Sonnet; cheaper than Opus at eval scale. |
| D5 | Evidence spans | LLM returns a **verbatim `quote`**; code computes char offsets via `note.find(quote)` | LLMs are unreliable at raw char offsets; substring matching is robust and verifiable. |
| D6 | Eval set | **Tier B (hand-curated synthetic) is the default**; Tier A (MIMIC-IV real codes) if PhysioNet access is ready | Don't block the build on weeks-long MIMIC credentialing. |
| D7 | Package manager / lint | `uv` + `ruff` + `pytest`, Pydantic **v2** | Matches portfolio default stack. |

## 3. Success criteria
- [ ] `code(note) -> list[CodeSuggestion]` returns ranked suggestions (code, description, confidence,
      evidence span) conforming to §7.
- [ ] **Hallucination rate = 0** on the test set (every suggested code exists in the loaded catalogue) —
      enforced by validator + test.
- [ ] **Recall@5** (note-level, see §8) reported for baseline vs RAG, at both **exact-code** and
      **3-char category** granularity, in a committed metrics table.
- [ ] Every suggestion carries a **valid evidence span** (`note[start:end] == quote`).
- [ ] CLI (`code-note`) + Streamlit UI both run from a fresh clone.

## 4. Tech stack
Python 3.11+, `uv`, Anthropic SDK, `chromadb`, `sentence-transformers`, Pydantic v2, `pandas`,
`pytest`, `ruff`, Streamlit. (No SNOMED/UMLS — out of scope, see §12.)

## 5. Data sources
**Codes (catalogue) — ICD-10-CM, required:**
- Primary: CMS **"ICD-10-CM Code Descriptions"** file from
  <https://www.cms.gov/medicare/coding-billing/icd-10-codes> (latest fiscal year). Use the simple
  `icd10cm_codes_YYYY.txt`: each line is `<code><whitespace><long description>`, where `<code>` has the
  decimal **removed** (e.g. `E119` = `E11.9`). Re-insert the dot after the 3rd char for display.
- Fallback (if the download is fragile): pip package **`simple_icd_10_cm`** (`get_all_codes()` +
  `get_description()`).
- Parse → cache to `data/icd10cm_catalogue.parquet` with columns `code, description`.

**Eval notes — synthetic-first:**
- **Tier B (default):** hand-curate **≥ 25** short synthetic notes in `data/eval/notes.jsonl`, each
  `{ "id", "text", "gold_codes": ["E11.9", ...] }`. Cover common presentations (diabetes, HTN, CHF,
  COPD, UTI, fracture, etc.) plus a few ambiguous/specificity cases. Generate with Claude, then a human
  sanity-checks the gold codes. **Document that these are synthetic and human-reviewed, not certified.**
- **Tier A (if available):** MIMIC-IV-Note discharge summaries joined to `diagnoses_icd`
  (filter `icd_version = 10`). Requires PhysioNet credentialing — keep the loader behind a flag; never
  commit MIMIC data.

## 6. Repo layout (target)
```
auto-medical-coder/
  pyproject.toml
  README.md
  data/
    icd10cm_catalogue.parquet      # built by ingest, git-ignored if large
    eval/notes.jsonl               # Tier B synthetic eval set (committed)
  src/auto_medical_coder/
    __init__.py
    models.py                      # §7 Pydantic contracts
    catalogue.py                   # load/parse ICD-10-CM -> parquet
    index.py                       # embed + Chroma build/query
    llm.py                         # clinical_core wrapper OR §9 fallback
    baseline.py                    # Phase 1: note -> codes, no retrieval
    rag.py                         # Phase 2-3: retrieve -> select/rank -> evidence
    coder.py                       # public API: code(note) -> list[CodeSuggestion]
    cli.py                         # `code-note` entrypoint
  app/streamlit_app.py             # Phase 4 demo
  eval/
    run_eval.py                    # baseline vs RAG -> metrics table
    metrics.py                     # §8 metric implementations
    REPORT.md                      # committed results table
  tests/
    test_catalogue.py
    test_index.py
    test_no_hallucination.py
    test_evidence_spans.py
    test_metrics.py
```

## 7. Data contracts (Pydantic v2 — `models.py`)
```python
from pydantic import BaseModel, Field, model_validator

class EvidenceSpan(BaseModel):
    quote: str                      # verbatim substring of the note (LLM-provided)
    start: int                      # char offset, computed via note.find(quote)
    end: int                        # start + len(quote)

class CodeSuggestion(BaseModel):
    code: str                       # ICD-10-CM, dotted form e.g. "E11.9"
    description: str                # catalogue description for `code`
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: EvidenceSpan
    rank: int = Field(ge=1)         # 1 = top suggestion

class CodingResult(BaseModel):
    note_id: str | None = None
    suggestions: list[CodeSuggestion]

    @model_validator(mode="after")
    def _ranks_unique_and_sorted(self):
        ranks = [s.rank for s in self.suggestions]
        assert ranks == sorted(ranks), "suggestions must be rank-ordered"
        assert len(set(ranks)) == len(ranks), "ranks must be unique"
        return self
```
**Invariants enforced by `rag.py` before returning:**
1. `code in catalogue` for every suggestion (else drop it → hallucination guard).
2. `note[start:end] == quote` for every evidence span (else drop the suggestion).
3. Suggestions sorted by `confidence` desc, `rank` assigned 1..N.

## 8. Metric definitions (`eval/metrics.py`)
Coding is **multi-label**. Define per note with gold set `G` and ranked predictions `P`:
- **Recall@k (note-level, primary):** `|topk(P) ∩ G| / |G|`, averaged over notes. Report **Recall@5**.
- **Granularity:** compute every metric twice —
  - **exact:** full dotted code match (`E11.9`).
  - **category:** truncate both sides to 3-char ICD category (`E11`) before matching (lenient; reflects
    that fine specificity is genuinely hard).
- **Precision@5 (note-level):** `|topk(P) ∩ G| / k` — report alongside recall.
- **Hallucination rate:** `(# predicted codes not in catalogue) / (# predicted codes)`, over all notes.
  **RAG target = 0.0.**
Output a markdown table (baseline vs RAG × exact vs category) to `eval/REPORT.md`.

## 9. `clinical_core` dependency + fallback
The plan *prefers* `clinical_core` (shared LLM wrapper, FHIR models), but **it may not exist yet** in the
portfolio. The agent must not block on it:
- **If `clinical_core` importable:** use its LLM wrapper + structured-output helper in `llm.py`.
- **Else (default for a cold start):** implement a **minimal self-contained `llm.py`** — thin Anthropic
  SDK wrapper reading `ANTHROPIC_API_KEY` + `MODEL` from env, with retry and JSON/structured-output
  parsing. Keep the surface small so it can later be swapped for `clinical_core` without touching
  `rag.py`/`baseline.py`.
- FHIR models are **not needed** for this project (note → codes is plain text in/out). Ignore unless B1/B2
  later require FHIR-wrapped output.

## 10. Execution phases

### Phase 0 — Setup & code catalogue
**Tasks:**
- [ ] Init repo with `uv`, `ruff`, `pytest`; create §6 layout.
- [ ] `catalogue.py`: download/parse ICD-10-CM (§5) → `data/icd10cm_catalogue.parquet` (dotted codes).
- [ ] `index.py`: embed `description` with `all-MiniLM-L6-v2`, build persistent Chroma collection;
      `query(text, k) -> list[(code, description, score)]`.
- [ ] Build the Tier B eval set (`data/eval/notes.jsonl`, ≥ 25 notes, human-reviewed gold codes).
**Acceptance (checkable):**
- `pytest tests/test_catalogue.py` — catalogue loads, codes are dotted, count > 60,000.
- `pytest tests/test_index.py` — `query("type 2 diabetes", k=5)` returns `E11.9` (or an `E11.*`) in top-5.

### Phase 1 — Baseline LLM coding
**Tasks:**
- [ ] `baseline.py`: prompt note → candidate codes directly (no retrieval), parse to `CodeSuggestion`s.
- [ ] `eval/run_eval.py --mode baseline`: compute §8 metrics.
**Deliverable:** baseline coder + recorded metrics.
**Acceptance:** baseline numbers written to `eval/REPORT.md`; **hallucination rate > 0** is expected and
documented (this is what motivates Phase 2).

### Phase 2 — RAG-constrained coding
**Tasks:**
- [ ] `rag.py`: extract candidate concepts from note → `index.query` per concept → assemble unique
      candidate set → LLM **selects/ranks from candidates only**.
- [ ] Enforce invariant §7.1 (drop any code not in the candidate/catalogue set).
**Deliverable:** RAG coder.
**Acceptance:**
- `pytest tests/test_no_hallucination.py` — **0** suggested codes outside the catalogue across the eval set.
- `eval/run_eval.py --mode rag` — Recall@5 (exact **and** category) **≥ baseline**; table updated.

### Phase 3 — Confidence & evidence
**Tasks:**
- [ ] Per-code `confidence` (0–1) from the selection step.
- [ ] Evidence: LLM returns a verbatim `quote`; `rag.py` computes offsets via `note.find(quote)` and
      enforces invariant §7.2 (drop suggestions whose quote isn't found).
- [ ] Frame as human-in-the-loop **suggestions, not autocoding** (surface in API docs + UI copy).
**Deliverable:** `coder.code(note) -> list[CodeSuggestion]` with evidence.
**Acceptance:** `pytest tests/test_evidence_spans.py` — every returned suggestion satisfies
`note[start:end] == quote`.

### Phase 4 — Evaluation & demo
**Tasks:**
- [ ] Finalise `eval/REPORT.md`: baseline vs RAG × exact vs category (Recall@5, Precision@5,
      hallucination rate).
- [ ] `cli.py` `code-note`: read a note file/stdin → print ranked codes + evidence.
- [ ] `app/streamlit_app.py`: paste note → ranked codes with **highlighted evidence spans** + confidence.
- [ ] README: problem → architecture diagram → demo GIF → "why this matters clinically" → privacy/licence
      note ("Built with synthetic data. ICD-10-CM (public); ICD-10-AM would require an IHACPA licence in
      production. No real PHI.").
**Acceptance:** `git clone` → `uv sync` → `code-note <sample>` works; `streamlit run app/streamlit_app.py`
renders; metrics table committed.

## 11. Portfolio deliverables
Baseline-vs-RAG metrics table (exact + category), evidence-span demo GIF, architecture diagram.
**LinkedIn angle:** *"Grounding an LLM in the real code catalogue: eliminating invented ICD-10 codes and
what it does (and doesn't) do for accuracy."*

## 12. Risks & scope
- **Specificity is the hard part**, not validity. Common conditions will look great; fine-grained
  specificity (laterality, combination codes, sequencing) will not — hence reporting category-level
  recall too, and scoping to **"suggestion assistant," not certified coding.**
- **SNOMED/UMLS, ICD-10-AM:** out of scope / licensed. ICD-10-CM alone is enough for the portfolio.
- **Eval honesty:** Tier B is synthetic + human-reviewed (state it plainly). If MIMIC-IV access lands,
  rerun Tier A for a stronger, real-data number.

## 13. Definition of done
RAG coder with **0 hallucinated codes**, valid evidence spans on every suggestion, committed
baseline-vs-RAG metrics table (exact + category), CLI + Streamlit demo running from a fresh clone, demo
GIF recorded, and README published with the privacy/licence note.
