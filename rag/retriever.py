# rag/retriever.py
# Responsible for retrieving relevant chunks from the vector store for a given query.
from rag.embeddings import get_embedding_model
from rag.vector_store import load_vector_store


def get_relevant_documents(query, k=3):
    """
    Retrieve the most relevant chunks for a given query.
    """

    embedding_model = get_embedding_model()

    vector_store = load_vector_store(embedding_model)

    results = vector_store.similarity_search(
        query=query,
        k=k
    )

    return results