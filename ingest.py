import json
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

DATA_DIR = Path(__file__).parent / "data"
PERSIST_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "recipe_mod"

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    encode_kwargs={"normalize_embeddings": True},
    query_encode_kwargs={"prompt": "Represent this sentence for searching relevant passages: "},
)


def load_jsonl_files(data_dir: Path) -> tuple[list[Document], list[str]]:
    documents = []
    ids = []
    for jsonl_path in sorted(data_dir.glob("*.jsonl")):
        with jsonl_path.open() as f:
            for line in f:
                row = json.loads(line)
                documents.append(Document(page_content=row["text"], metadata=row["metadata"]))
                ids.append(row["id"])
    return documents, ids


def main() -> None:
    documents, ids = load_jsonl_files(DATA_DIR)
    print(f"Loaded {len(documents)} chunks from {DATA_DIR}")

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(PERSIST_DIR),
    )
    vector_store.add_documents(documents=documents, ids=ids)
    print(f"Ingested into Chroma collection '{COLLECTION_NAME}' at {PERSIST_DIR}")

if __name__ == "__main__":
    main()