"""Auto Medical Coder — grounded ICD-10-CM coding assistant.

Public API: ``auto_medical_coder.code``.

Design in one paragraph: a clinical note is (1) understood as a set of candidate concepts,
(2) each concept retrieves real ICD-10-CM codes from a local embedding index of the catalogue,
and (3) an LLM selects and ranks *only* from the retrieved candidate set, returning a verbatim
evidence quote per code. Constraining output to the catalogue eliminates invented codes; the
honest headline is retrieval recall + grounded-vs-baseline accuracy (see eval/REPORT.md).
"""

from auto_medical_coder.models import CodeSuggestion, CodingResult, EvidenceSpan

__all__ = ["code", "CodeSuggestion", "CodingResult", "EvidenceSpan"]
__version__ = "0.1.0"


def __getattr__(name: str):
    # Lazy: ``code`` pulls the full RAG pipeline (and torch/chroma) only when requested.
    if name == "code":
        from auto_medical_coder.coder import code

        return code
    raise AttributeError(name)
