from pathlib import Path

from fastapi import APIRouter, UploadFile, File

from app.pdf_loader import extract_text_from_pdf
from app.chunking import split_text
from app.embedding import generate_embeddings
from app.vector import store_chunks

router = APIRouter()

UPLOAD_DIR = Path("data/pdfs")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@router.post("/ingest")
async def ingest_pdf(file: UploadFile = File(...)):

    # Save uploaded PDF
    pdf_path = UPLOAD_DIR / file.filename

    with open(pdf_path, "wb") as buffer:
        buffer.write(await file.read())

    # Extract text
    text = extract_text_from_pdf(str(pdf_path))

    # Split into chunks
    chunks = split_text(text)

    # Generate embeddings
    embedding = generate_embeddings(chunks)

    # Store in ChromaDB
    store_chunks(
        chunks=chunks,
        embeddings=embedding,
        filename=file.filename
    )

    # Return response
    return {
        "status": "Success",
        "filename": file.filename,
        "total_characters": len(text),
        "chunks": len(chunks)
    }