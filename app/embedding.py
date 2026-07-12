from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def generate_embeddings(chunks):
    embeddings = model.encode(chunks)
    return embeddings.tolist()


def generate_query_embedding(question):
    embedding = model.encode(question)
    return embedding.tolist()