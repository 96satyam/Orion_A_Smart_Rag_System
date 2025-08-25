# main.py
from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse
import shutil
import os

from libs.orion_engine import OrionEngine
from libs.rag.ingestion_service import IngestionService # <-- New Import

# --- Application Setup ---
app = FastAPI(title="Orion RAG API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)

# --- Global Engine and Service Instances ---
# We initialize these once when the server starts.
engine = OrionEngine()
ingestion_service = IngestionService(client=engine.client) # <-- New: Initialize our service

# --- API Endpoints ---
@app.get("/query/")
async def query_endpoint(query: str):
    def stream_generator():
        try:
            for chunk in engine.query(query):
                yield chunk
        finally:
            print("Stream finished.")
    return EventSourceResponse(stream_generator())

@app.post("/upload/")
async def upload_endpoint(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """
    Receives a file, saves it, and triggers the ingestion process
    as a background task.
    """
    uploads_dir = "uploads"
    os.makedirs(uploads_dir, exist_ok=True)
    file_path = os.path.join(uploads_dir, file.filename)
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    # --- THIS IS THE FIX ---
    # Add the ingestion task to the background queue.
    # FastAPI will run this after the response has been sent.
    background_tasks.add_task(ingestion_service.ingest_document, file_path)
    # -----------------------
    
    print(f"File '{file.filename}' received. Queued for background ingestion.")
    return {"filename": file.filename, "status": "queued_for_ingestion"}

@app.get("/")
def read_root():
    return {"message": "Welcome to the Orion API"}