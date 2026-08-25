import pytest
from langchain_chroma import Chroma

from ingest import COLLECTION_NAME, PERSIST_DIR, embeddings


@pytest.fixture(scope="module")
def vector_store():
    if not PERSIST_DIR.exists():
        pytest.fail(f"{PERSIST_DIR} does not exist — run `python ingest.py` first.")
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(PERSIST_DIR),
    )


def test_collection_is_populated(vector_store):
    count = vector_store._collection.count()
    assert count > 0, "Chroma collection is empty — did ingest.py run successfully?"


def test_retrieves_relevant_egg_substitute(vector_store):
    results = vector_store.similarity_search(
        "what can I use instead of eggs for binding in cookies?", k=3
    )
    assert results, "No results returned from similarity search"
    assert any(
        doc.metadata.get("original_ingredient") == "egg"
        and doc.metadata.get("function") == "binding"
        for doc in results
    ), f"Expected an egg/binding chunk in top results, got: {[d.metadata for d in results]}"


def test_retrieves_relevant_buttermilk_substitute(vector_store):
    results = vector_store.similarity_search(
        "substitute for buttermilk in pancakes", k=3
    )
    assert results, "No results returned from similarity search"
    assert any(
        doc.metadata.get("original_ingredient") == "buttermilk" for doc in results
    ), f"Expected a buttermilk chunk in top results, got: {[d.metadata for d in results]}"
