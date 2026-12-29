"""Search the runbooks by words and by meaning, then combine both rankings."""
import logging
import os
import re
from functools import lru_cache
from pathlib import Path

from src.db.connection import connect

RUNBOOKS = Path("docs/runbooks")
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"  # small enough to run on a CPU
log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def embedder():
    """The embedding model, or None if it is switched off or cannot be loaded."""
    if os.getenv("EMBEDDINGS", "on") == "off":
        return None
    try:
        from fastembed import TextEmbedding

        return TextEmbedding(EMBEDDING_MODEL, cache_dir=os.getenv("EMBEDDING_CACHE"))
    except Exception as error:
        log.warning("Meaning search is off, using word search only: %s", error)
        return None


def as_vector(values):
    return "[" + ",".join(f"{v:.6f}" for v in values) + "]"


def split_runbook(path):
    """One chunk per '## ' section, so each result is a complete instruction."""
    title, *sections = re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)
    title = title.strip().lstrip("# ")
    for section in sections:
        heading, _, body = section.partition("\n")
        yield title, heading.strip(), " ".join(body.split())


def build_index():
    chunks = [c for path in sorted(RUNBOOKS.glob("*.md")) for c in split_runbook(path)]
    model = embedder()
    vectors = [None] * len(chunks)
    if model:
        vectors = [as_vector(v) for v in model.embed([" - ".join(c) for c in chunks])]
    with connect() as conn, conn.cursor() as cursor:
        cursor.execute("TRUNCATE document_chunks RESTART IDENTITY")
        cursor.executemany(
            "INSERT INTO document_chunks (source, section, content, embedding) "
            "VALUES (%s, %s, %s, %s::vector)",
            [(*chunk, vector) for chunk, vector in zip(chunks, vectors)])
    return len(chunks), model is not None


def search(question, limit=4):
    """Reciprocal rank fusion: a section scores well if either search ranks it high."""
    scores, found = {}, {}
    with connect() as conn:
        # Any matching word counts, the best matches come first.
        rankings = [conn.execute(
            """SELECT id, source, section, content FROM document_chunks,
                      (SELECT CAST(replace(CAST(plainto_tsquery('english', %s) AS text),
                                           '&', '|') AS tsquery) AS q) AS wanted
               WHERE words @@ q ORDER BY ts_rank(words, q, 1) DESC, id LIMIT 10""",
            (question,)).fetchall()]
        model = embedder()
        if model:
            vector = as_vector(next(iter(model.query_embed(question))))
            rankings.append(conn.execute(
                """SELECT id, source, section, content FROM document_chunks
                   WHERE embedding IS NOT NULL
                   ORDER BY embedding <=> %s::vector LIMIT 10""", (vector,)).fetchall())
    for ranking in rankings:
        for rank, (chunk_id, source, section, content) in enumerate(ranking):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (60 + rank)
            found[chunk_id] = {"source": f"{source} > {section}", "content": content}
    best = sorted(scores, key=scores.get, reverse=True)[:limit]
    return [found[i] for i in best]


if __name__ == "__main__":
    count, with_meaning = build_index()
    print(f"Indexed {count} runbook sections. Meaning search: {'on' if with_meaning else 'off'}")
