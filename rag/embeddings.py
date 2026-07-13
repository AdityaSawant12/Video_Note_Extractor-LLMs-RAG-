# rag/embeddings.py
# Responsible for generating embeddings for text chunks in the RAG pipeline.
from langchain_huggingface import HuggingFaceEmbeddings


def get_embedding_model():
    """
    Load the HuggingFace embedding model.
    """

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return embeddings