from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents):
    """
    Split LangChain documents into smaller chunks and
    attach metadata to each chunk.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    # Add chunk numbers
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i + 1

    return chunks