from fastapi import FastAPI

from app.ingestion import router as ingestion_router
from app.retrieval import router as retrieval_router
from app.evaluation import router as evaluation_router

app = FastAPI(title="RAG API")

app.include_router(ingestion_router)
app.include_router(retrieval_router)
app.include_router(evaluation_router)


@app.get("/")
def home():
    return {"message": "RAG API"}