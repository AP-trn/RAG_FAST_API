from fastapi import APIRouter
from pydantic import BaseModel

from app.embedding import generate_query_embedding
from app.vector import retrieve_chunks
from app.llm import generate_answer

router = APIRouter()


class QueryRequest(BaseModel):
    question: str


@router.post("/retrieve")
async def retrieve(request: QueryRequest):

    # Generate embedding for the user's question
    query_embedding = generate_query_embedding(request.question)

    # Retrieve relevant chunks from ChromaDB
    results = retrieve_chunks(query_embedding)

    # Extract the retrieved documents
    documents = results["documents"][0]

    # Combine them into a single context string
    context = "\n\n".join(documents)

    # Send the context + question to the LLM
    answer = generate_answer(
        context=context,
        question=request.question
    )

    return {
        "question": request.question,
        "answer": answer,
        "sources": results["metadatas"][0]
    }