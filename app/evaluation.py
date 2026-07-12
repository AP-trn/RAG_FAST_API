from fastapi import APIRouter
from pydantic import BaseModel

from app.embedding import generate_query_embedding
from app.vector import retrieve_chunks
from app.llm import generate_answer

# Ragas imports (we'll add these)
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)

router = APIRouter()


class EvaluationRequest(BaseModel):
    question: str
    ground_truth: str


@router.post("/evaluate")
async def evaluate_endpoint(request: EvaluationRequest):

    # Generate embedding
    query_embedding = generate_query_embedding(request.question)

    # Retrieve chunks
    results = retrieve_chunks(query_embedding)

    documents = results["documents"][0]

    # Build context
    context = "\n\n".join(documents)

    # Generate answer
    answer = generate_answer(
        context=context,
        question=request.question
    )

    dataset = Dataset.from_dict({
        "question": [request.question],
        "answer": [answer],
        "contexts": [documents],
        "ground_truth": [request.ground_truth]
    })

    result = evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall
        ]
    )

    return result