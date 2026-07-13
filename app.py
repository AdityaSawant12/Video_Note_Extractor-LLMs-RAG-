from rag.pipeline import RAGPipeline

print("=" * 70)
print("Video Note Extractor using AI")
print("=" * 70)

pipeline = RAGPipeline()

while True:

    question = input("\nAsk a question (type 'exit' to quit): ")

    if question.lower() == "exit":
        break

    result = pipeline.ask(question)

    print("\n" + "=" * 70)

    print("ANSWER\n")
    print(result["answer"])

    print("\n" + "-" * 70)
    print("DETAILS")

    print(f"Model              : {result['model']}")
    print(f"Retrieved Chunks   : {result['retrieved_chunks']}")
    print(f"Response Time      : {result['response_time']} sec")

    print("\n" + "-" * 70)
    print("SOURCES")

    for doc in result["sources"]:

        print(f"\nChunk ID : {doc.metadata['chunk_id']}")
        print(f"Source   : {doc.metadata['source']}")

        print("\nPreview:")
        print(doc.page_content[:150] + "...")

        print("-" * 70)