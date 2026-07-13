# rag/loader.py
# Responsible for loading and reading documents/transcripts for the RAG pipeline.
from langchain_community.document_loaders import TextLoader


def load_transcript(path):
    """
    Load transcript.txt as LangChain Document(s).
    """
    loader = TextLoader(path, encoding="utf-8")
    documents = loader.load()
    return documents