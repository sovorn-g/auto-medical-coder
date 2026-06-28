# Auto Medical Coder

A grounded **ICD-10-CM coding assistant**: given a clinical note, it suggests ranked diagnosis
codes — each with a **confidence score** and a **verbatim evidence span** from the note. An LLM
selects and ranks **only from codes retrieved** from a local embedding index of the real ICD-10-CM
catalogue, so every suggested code is a valid catalogue code.

> **The honest headline is *retrieval recall and grounded accuracy*, not "zero invented codes".**
> Zero invented codes is a trivial consequence of constraining output to the catalogue. The real
> question is whether the right code reaches the candidate set, and how grounded coding compares to
> a naive baseline on a labelled set. That is what [`eval/REPORT.md`](eval/REPORT.md) reports.

---

## Why this matters clinically

Coding is the bridge between clinical reasoning and the billing/quality data that downstream
systems run on. Two failure modes dominate:

1. **Invented codes** — an LLM hallucinates a plausible-looking but non-existent code (or a stale
   code from an older ICD edition). Claims bounce; quality metrics corrupt.
2. **Specificity miss** — the *category* is right (diabetes, hypertension) but the precise code
   (which complication, which laterality, which encounter type) is not. This is genuinely hard,
   especially for combination codes and 7th-character extensions.

This assistant makes *failure mode 1 mechanically impossible* by construction (output ⊆ catalogue),
then measures where it stands on *failure mode 2* honestly — at both **exact** (full dotted code)
and **3-char category** granularity, baseline vs RAG.

> ⚠️ These are **suggestions for a human coder, not an automatic coding decision.** A coder still
> confirms specificity (laterality, encounter type, sequencing) before anything reaches a claim.

---

## Architecture

```
                      ┌───────────────┐
   clinical note ───▶ │  concept      │  LLM extracts up to 8 candidate-diagnosis phrases
                      │  extraction   │  (cheap, structured output)
                      └──────┬────────┘
                             │ phrases + whole-note query
                             ▼
                      ┌───────────────┐  sentence-transformers/all-MiniLM-L6-v2 embeddings
   ICD-10-CM  ──────▶ │   embedding   │  (~75k codes, embedded once, persistent Chroma)
   catalogue         │   + Chroma    │  query(concept, k) -> [(code, description, score)]
   (CMS FY2027)      └──────┬────────┘
                             │ union, de-dup, score-cap = candidate set (real codes only)
                             ▼
                      ┌───────────────┐  LLM selects & ranks ONLY from candidates;
                      │ select & rank │  verbatim evidence quote per code
                      └──────┬────────┘
                             │ guard: drop codes not in candidate set  (invariant 1)
                             │ guard: drop quotes not found verbatim    (invariant 2)
                             ▼
            ranked CodeSuggestion[]{code, description, confidence, evidence, rank}
```

**Why retrieval-first?** Constraining the LLM to the retrieved candidate set turns
hallucination from an open-ended risk into an enforceable invariant. The LLM's job shrinks from
"guess a code" to "pick from these real ones and justify each with a quote."

**Data contracts** (`models.py`): `EvidenceSpan`, `CodeSuggestion`, `CodingResult` — the stable
integration surface for downstream portfolio projects (B1, B2).

---

## Quickstart

```bash
git clone <repo> && cd auto-medical-coder
uv sync --extra dev --extra app        # deps + ruff/pytest/streamlit

# 1. build the catalogue cache (downloads FY2027 ICD-10-CM from CMS) + embedding index
uv run python -m auto_medical_coder.catalogue
uv run python -m auto_medical_coder.index        # ~75k codes, a few minutes the first time

# 2. configure your model (provider-agnostic via LiteLLM)
cp .env.example .env        # set MODEL + API_KEY (e.g. anthropic/claude-sonnet-4-5)

# 3. code a note from a file or stdin
uv run code-note path/to/note.txt
echo "type 2 diabetes on metformin; essential hypertension" | uv run code-note

# 4. run the eval (baseline vs RAG) and write eval/REPORT.md
uv run python eval/run_eval.py --mode both

# 5. launch the Streamlit demo with highlighted evidence spans
streamlit run app/streamlit_app.py
```

### CLI example

```text
$ echo "55 y/o male with type 2 diabetes mellitus, well controlled on metformin. Also has essential hypertension." | uv run code-note

# Coding suggestions: 2 codes

  1. I10  (100%)
     Essential (primary) hypertension
     evidence: "essential hypertension"  [62:84]

  2. E11.9  (95%)
     Type 2 diabetes mellitus without complications
     evidence: "type 2 diabetes mellitus"  [17:41]

These are suggestions for a human coder, not an automatic coding decision.
```

---

## Evaluation

Eval set: **Tier B** — 31 short synthetic notes (`data/eval/notes.jsonl`) with hand-reviewed gold
codes, covering common presentations (diabetes, HTN, CHF, COPD, UTI, sepsis, stroke, fracture,
…) plus a few specificity cases. **These are synthetic and human-reviewed, not certified.** Gold
codes were re-curated to FY2027 ICD-10-CM canonical forms (some 4-/5-char codes gained
7th-character specificity in current editions).

Run:

```bash
uv run python eval/run_eval.py --mode both        # uses per-mode prediction cache for reproducibility
uv run python eval/run_eval.py --mode rag --refresh   # re-run the coder live, refresh cache
```

**Latest results** (see [`eval/REPORT.md`](eval/REPORT.md) for the committed table):

| Mode     | Granularity | Recall@5 | Precision@5 | Hallucination rate |
|----------|-------------|---------:|------------:|-------------------:|
| baseline | exact       |    0.661 |       0.155 |             0.0833 |
| baseline | category    |    0.935 |       0.213 |             0.0833 |
| **rag**  | **exact**   |  **0.726** |   **0.168** |          **0.0000** |
| **rag**  | category    |  **0.952** |   **0.219** |          **0.0000** |

**How to read it.** RAG drives the hallucination rate to **0.0000** (every suggested code is a real
catalogue code) and **improves exact Recall@5** (0.661 → 0.726) and category Recall@5 (0.935 →
0.952) over the naive baseline. The gap between exact (0.726) and category (0.952) recall is the
specificity gap — the category is almost always right; the precise code is the hard part. That
gap, not validity, is where production effort would go.

---

## Project layout

```
auto-medical-coder/
  pyproject.toml          README.md
  .env.example            M  # MODEL + API_KEY (LiteLLM); never commit .env
  data/
    icd10cm_catalogue.parquet   # built by ingest, git-ignored (can be rebuilt)
    eval/notes.jsonl            # Tier B synthetic eval set (committed)
  src/auto_medical_coder/
    models.py             # Pydantic v2 contracts (EvidenceSpan, CodeSuggestion, CodingResult)
    catalogue.py          # fetch + parse CMS ICD-10-CM -> parquet (dotted codes)
    index.py              # MiniLM embeddings + persistent Chroma; query()
    llm.py                # thin LiteLLM wrapper (§9 fallback); swappable for clinical_core
    rag.py                # concept -> retrieve -> select-from-candidates; invariants 1-3
    baseline.py           # naive note->codes (no retrieval); the comparison point
    coder.py              # public code(note) / code_result(note)
    cli.py                # `code-note` entrypoint
  app/streamlit_app.py    # paste note -> ranked codes + highlighted evidence
  eval/
    metrics.py            # Recall@5 / Precision@5 (exact + category) + hallucination rate
    run_eval.py           # baseline vs RAG -> REPORT.md
    REPORT.md             # committed metrics table
  tests/
    test_catalogue.py test_index.py test_metrics.py
    test_no_hallucination.py test_evidence_spans.py
```

---

## Configure the LLM

The wrapper is provider-agnostic via [LiteLLM][litellm]. Set in `.env` (copy `.env.example`):

| Var              | Example                       | Notes                                   |
|------------------|-------------------------------|-----------------------------------------|
| `MODEL`          | `anthropic/claude-sonnet-4-5` | any LiteLLM model string                 |
| `API_KEY`        | `sk-...`                      | key for the chosen provider              |
| `LLM_TEMPERATURE`| `0.0`                         | deterministic selection                  |
| `LLM_MAX_TOKENS` | `4000`                        |                                         |

The fallback wrapper is intentionally small; it can be swapped for a shared `clinical_core`
package later without touching `rag.py`/`baseline.py`.

[litellm]: https://github.com/BerriAI/litellm

---

## Privacy & licence

- **Built entirely with synthetic data.** No real PHI anywhere in this repo.
- **ICD-10-CM** (US CDC/CMS) is public and freely redistributable; the catalogue is rebuilt from
  CMS files so no licensed data is committed.
- **ICD-10-AM** (AU/NZ) is **licensed via [IHACPA][ihacpa]** and is *not* downloadable by an
  automated agent; production deployment to ANZ codes would require that licence.
- The catalogue cache (`data/icd10cm_catalogue.parquet`) and the embedding index
  (`data/chroma/`) are derived and can be rebuilt from CMS sources; they are git-ignored.

[ihacpa]: https://www.ihacpa.gov.au/

## Scope (explicitly out)

SNOMED CT / UMLS / ICD-10-PCS / ICD-10-AM are out of scope. This is an ICD-10-CM **diagnosis**
coding assistant, scoped to suggestions — not certified coding, and not a substitute for a coder
confirming specificity before billing.