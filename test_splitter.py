from rag.loader import load_transcript
from rag.splitter import split_documents

docs = load_transcript("output/transcript.txt")

chunks = split_documents(docs)

print(f"\nTotal Chunks : {len(chunks)}\n")

for chunk in chunks:

    print("=" * 70)

    print("Chunk ID :", chunk.metadata["chunk_id"])

    print("Source :", chunk.metadata["source"])

    print("-" * 70)

    print(chunk.page_content[:250])

    print("\n")