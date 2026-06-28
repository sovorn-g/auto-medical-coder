# Auto Medical Coder — Evaluation Report

**Eval set:** Tier B synthetic notes (human-reviewed gold codes; not certified). See `data/eval/notes.jsonl`.
**Metrics:** multi-label, note-averaged. Recall@5 / Precision@5 at **exact** (full dotted code) and **3-char category** granularity. Hallucination rate = predicted codes not in the ICD-10-CM catalogue ÷ all predicted.

| Mode | Granularity | Recall@5 | Precision@5 | Hallucination rate | Notes | Predictions |
|---|---|---:|---:|---:|---:|---:|
| baseline | exact | 0.661 | 0.155 | 0.0833 | 31 | 48 |
| baseline | category | 0.935 | 0.213 | 0.0833 | 31 | 48 |
| rag | exact | 0.726 | 0.168 | 0.0000 | 31 | 51 |
| rag | category | 0.952 | 0.219 | 0.0000 | 31 | 51 |

**Reading the table:** RAG constraining output to the retrieved candidate set drives the hallucination rate to 0.0 (every suggested code is a real catalogue code). Improvement in Recall@5 from baseline → RAG — especially at exact granularity — is the grounded-coding signal; category-level recall shows where specificity, not validity, is the hard part.
