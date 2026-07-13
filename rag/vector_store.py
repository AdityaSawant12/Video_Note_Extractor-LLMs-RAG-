import os

from langchain_community.vectorstores import FAISS

VECTOR_DB_PATH = "vector_db"


def create_vector_store(chunks, embedding_model):
    """
    Create and save the FAISS vector database (global / legacy path).
    """

    print("Generating embeddings and building FAISS index...")

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embedding_model
    )

    os.makedirs(VECTOR_DB_PATH, exist_ok=True)

    vector_store.save_local(VECTOR_DB_PATH)

    print("\nVector database created successfully!")
    print(f"Saved to '{VECTOR_DB_PATH}'")


def load_vector_store(embedding_model):
    """
    Load an existing FAISS vector database (global / legacy path).
    """

    return FAISS.load_local(
        VECTOR_DB_PATH,
        embedding_model,
        allow_dangerous_deserialization=True
    )


# ------------------------------------------------------------------
# Per-video helpers — each video gets its own FAISS index stored at
# data/videos/<video_id>/vector_db/
# ------------------------------------------------------------------

def _per_video_db_path(video_id: str) -> str:
    return os.path.join("data", "videos", video_id, "vector_db")


def create_vector_store_for_video(chunks, embedding_model, video_id: str):
    """
    Create and save a FAISS vector database scoped to a single video.
    Stored at data/videos/<video_id>/vector_db/.
    Previous data for this video_id is overwritten intentionally so
    re-processing always produces a fresh index.
    """

    db_path = _per_video_db_path(video_id)
    os.makedirs(db_path, exist_ok=True)

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embedding_model
    )

    vector_store.save_local(db_path)

    return vector_store


def load_vector_store_for_video(embedding_model, video_id: str):
    """
    Load the FAISS index for a specific video.
    Raises FileNotFoundError if not yet processed.
    """

    db_path = _per_video_db_path(video_id)

    if not os.path.exists(db_path):
        raise FileNotFoundError(
            f"No vector database found for video '{video_id}'. "
            "Please process the video first."
        )

    return FAISS.load_local(
        db_path,
        embedding_model,
        allow_dangerous_deserialization=True
    )


def video_vector_store_exists(video_id: str) -> bool:
    """
    Return True if a FAISS index already exists for the given video_id.
    """
    db_path = _per_video_db_path(video_id)
    index_file = os.path.join(db_path, "index.faiss")
    return os.path.exists(index_file)