import time

from rag.embeddings import get_embedding_model
from rag.vector_store import load_vector_store, load_vector_store_for_video
from rag.qa_chain import generate_answer


class RAGPipeline:
    """
    RAG pipeline that can operate in two modes:

    1. Per-video mode (recommended):
       RAGPipeline(video_id="abc123")
       Loads the FAISS index saved at data/videos/<video_id>/vector_db/.

    2. Legacy / global mode:
       RAGPipeline()
       Loads from the global 'vector_db/' folder (backward compat).
    """

    def __init__(self, video_id: str = None):

        self.video_id = video_id

        self.embedding_model = get_embedding_model()

        if video_id:
            self.vector_store = load_vector_store_for_video(
                self.embedding_model,
                video_id
            )
        else:
            self.vector_store = load_vector_store(self.embedding_model)

    def ask(self, question: str) -> dict:

        start_time = time.time()

        documents = self.vector_store.similarity_search(
            query=question,
            k=3
        )

        answer = generate_answer(question, documents)

        end_time = time.time()

        return {
            "question": question,
            "answer": answer,
            "sources": documents,
            "retrieved_chunks": len(documents),
            "response_time": round(end_time - start_time, 2),
            "model": "gemini-2.5-flash"
        }