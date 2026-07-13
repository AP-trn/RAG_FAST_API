from fastapi import APIRouter
from pydantic import BaseModel

from app.embedding import generate_query_embedding
from app.vector import retrieve_chunks
from app.llm import generate_answer
from app.memory import get_history, save_message

router = APIRouter()


class QueryRequest(BaseModel):
    session_id: str
    question: str


@router.post("/retrieve")
async def retrieve(request: QueryRequest):

    history = get_history(request.session_id)

    conversation = ""

    for item in history:
        conversation += f"{item['role']}: {item['message']}\n"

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
        question=request.question,
        history=conversation
    )

    save_message(request.session_id, "user", request.question)
    save_message(request.session_id, "assistant", answer)

    return {
        "question": request.question,
        "answer": answer,
        "sources": results["metadatas"][0]
    }