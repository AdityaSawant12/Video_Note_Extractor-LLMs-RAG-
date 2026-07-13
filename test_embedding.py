from rag.embeddings import get_embedding_model

embedding_model = get_embedding_model()

vector = embedding_model.embed_query(
    "Artificial Intelligence is transforming the world."
)

print("Vector Length :", len(vector))

print()

print("First 10 Values:")

print(vector[:10])