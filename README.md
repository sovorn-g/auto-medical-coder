# Auto Medical Coder

Grounded ICD-10-CM coding assistant: a clinical note → ranked code **suggestions**, each with a
confidence score and a verbatim evidence span. An LLM selects/ranks **only from codes retrieved**
from a local embedding index of the real ICD-10-CM catalogue, so suggested codes are always valid.

> Clinical coding is hard at the specificity level, not the validity level. The headline here is
> **retrieval recall and honest eval**, not "zero invented codes" (that is a trivial consequence of
> constraining output to the catalogue). See [`eval/REPORT.md`](eval/REPORT.md) for baseline-vs-RAG
> metrics at exact- and 3-char-category granularity.

## Status
Build in progress — see `execute-plan.md`. This README is finalised in Phase 4.