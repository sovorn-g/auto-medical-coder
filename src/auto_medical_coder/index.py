"""Embed the ICD-10-CM catalogue and query it via a persistent local Chroma collection
(execute-plan §4, §6). Embeddings are ``all-MiniLM-L6-v2`` (local, free, deterministic).

Two entry points:
- ``build_index(force=False)`` — embed all catalogue descriptions (idempotent; skips if present).
- ``query(text, k)`` — return the top-k ``[(code, description, score)]`` for a free-text query.

We embed *descriptions* (not codes) so a clinical-English query like ``"type 2 diabetes"`` lands
on the right codes. Chroma returns cosine-distance; we map it to a similarity ``score`` in [0,1].
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from auto_medical_coder.catalogue import load_catalogue
from auto_medical_coder.config import get_settings

log = logging.getLogger(__name__)

_EMBEDDER: MiniLMEmbedder | None = None
_COLLECTION: Any = None


@dataclass
class Hit:
    code: str
    description: str
    score: float

    def as_tuple(self) -> tuple[str, str, float]:
        return self.code, self.description, self.score


class MiniLMEmbedder:
    """Sentence-Transformers embedder, lazily loaded (torch is heavy at import)."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # local import

        self.model = SentenceTransformer(model_name)
        # sentence-transformers renamed get_sentence_embedding_dimension -> get_embedding_dimension
        dim_fn = (
            getattr(self.model, "get_embedding_dimension", None)
            or self.model.get_sentence_embedding_dimension
        )
        self.dim = dim_fn()

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = self.model.encode(
            texts,
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return vecs.tolist()


def get_embedder() -> MiniLMEmbedder:
    global _EMBEDDER
    if _EMBEDDER is None:
        s = get_settings()
        _EMBEDDER = MiniLMEmbedder(s.embed_model)
    return _EMBEDDER


def _open_collection():
    """Open (creating if needed) the persistent Chroma collection."""
    global _COLLECTION
    if _COLLECTION is not None:
        return _COLLECTION
    import chromadb  # local import

    s = get_settings()
    Path(s.chroma_dir).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=s.chroma_dir)
    _COLLECTION = client.get_or_create_collection(
        name=s.collection_name, metadata={"hnsw:space": "cosine"}
    )
    return _COLLECTION


def collection_count() -> int:
    return _open_collection().count()


def build_index(force: bool = False) -> int:
    """Embed all catalogue descriptions into the persistent Chroma collection.

    Idempotent: if the collection already holds the full catalogue, do nothing unless ``force``.
    Returns the number of embeddings stored.
    """
    coll = _open_collection()
    df = load_catalogue()
    n = len(df)
    if coll.count() == n and not force:
        log.info("index already built (%d rows); skipping", n)
        return n

    if force and coll.count():
        # recreate to avoid id collisions from a partial/old build
        log.info("force rebuild: dropping existing %d rows", coll.count())
        s = get_settings()
        import chromadb

        client = chromadb.PersistentClient(path=s.chroma_dir)
        try:
            client.delete_collection(s.collection_name)
        except Exception:  # noqa: BLE001
            pass
        coll = client.get_or_create_collection(
            name=s.collection_name, metadata={"hnsw:space": "cosine"}
        )
        global _COLLECTION
        _COLLECTION = coll

    emb = get_embedder()
    codes = df["code"].tolist()
    descs = df["description"].tolist()
    log.info("embedding %d catalogue descriptions...", n)
    vectors = emb.embed(descs)
    ids = [c.replace(".", "_") for c in codes]
    metas = [{"code": c, "description": d} for c, d in zip(codes, descs, strict=True)]
    # Chroma add is batched internally; we still chunk to be safe on RAM.
    CHUNK = 2000
    for i in range(0, n, CHUNK):
        j = min(i + CHUNK, n)
        coll.upsert(
            ids=ids[i:j],
            embeddings=vectors[i:j],
            metadatas=metas[i:j],
        )
    log.info("indexed %d codes", coll.count())
    return coll.count()


def query(text: str, k: int = 10) -> list[Hit]:
    """Return top-k catalogue hits for a free-text query, scored by cosine similarity in [0,1]."""
    coll = _open_collection()
    if coll.count() == 0:
        build_index()
    emb = get_embedder()
    qv = emb.embed([text])[0]
    res = coll.query(query_embeddings=[qv], n_results=k, include=["metadatas", "distances"])
    metas = res["metadatas"][0]
    dists = res["distances"][0]
    hits: list[Hit] = []
    for meta, dist in zip(metas, dists, strict=True):
        # cosine distance -> similarity
        score = max(0.0, 1.0 - float(dist))
        hits.append(Hit(code=meta["code"], description=meta["description"], score=score))
    return hits


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    n = build_index()
    print(f"index built: {n} codes")
    print(query("type 2 diabetes, no complications", k=5))
