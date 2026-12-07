"""Build the chunk index (and vectors, if an embedder is configured).

uv run python -m sidekick.retrieval.ingest --rebuild
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sidekick.config import Settings, get_settings
from sidekick.retrieval.chunking import chunk_corpus
from sidekick.retrieval.documents import load_corpus
from sidekick.retrieval.embeddings import make_embedder
from sidekick.retrieval.hybrid import meta_path, save_chunks


def ingest(settings: Settings) -> dict[str, object]:
    started = time.perf_counter()
    docs = load_corpus(Path(settings.corpus_dir) / "help_center")
    chunks = chunk_corpus(docs)
    save_chunks(chunks, settings.chunks_path)
    meta: dict[str, object] = {
        "n_docs": len(docs),
        "n_chunks": len(chunks),
        "embedder": None,
    }

    embedder = make_embedder(settings)
    if embedder is not None:
        from sidekick.retrieval.dense import QdrantStore

        vectors = embedder.embed_documents([c.index_text for c in chunks])
        store = QdrantStore(settings.qdrant_collection, settings.qdrant_url, settings.qdrant_path)
        store.recreate(dim=len(vectors[0]))
        store.upsert(chunks, vectors)
        store.client.close()  # embedded mode holds a file lock until closed
        meta.update(
            embedder=embedder.name,
            dim=len(vectors[0]),
            collection=settings.qdrant_collection,
        )

    meta["seconds"] = round(time.perf_counter() - started, 2)
    meta_path(settings).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="rebuild even if an index exists")
    args = parser.parse_args()
    settings = get_settings()
    if settings.chunks_path.exists() and not args.rebuild:
        print(f"Index already at {settings.chunks_path}; use --rebuild to rebuild.")
        return
    print(json.dumps(ingest(settings), indent=2))


if __name__ == "__main__":
    main()
