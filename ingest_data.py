# ingest_data.py
import os
import weaviate
from dotenv import load_dotenv  # <-- New Import
from langchain_weaviate import WeaviateVectorStore
from langchain_openai import OpenAIEmbeddings

from libs.rag.ingestion import ingest_local_pdf, chunk_documents

# Configuration
PDF_PATH = "data/book.pdf"
COLLECTION_NAME = "Orion"

def main():
    """
    Connects to Weaviate, clears any old data, and ingests new documents.
    This process is idempotent.
    """
    # --- THIS IS THE FIX ---
    # Load environment variables from the .env file into the environment
    load_dotenv()
    # -----------------------
    
    print("--- Starting data ingestion process ---")

    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY not found. Make sure it is set in your .env file.")

    client = weaviate.connect_to_local()
    print("Successfully connected to Weaviate.")

    if client.collections.exists(COLLECTION_NAME):
        print(f"Collection '{COLLECTION_NAME}' already exists. Deleting it.")
        client.collections.delete(COLLECTION_NAME)
        print("Collection deleted.")

    documents = ingest_local_pdf(PDF_PATH)
    chunked_docs = chunk_documents(documents)

    print(f"Creating collection '{COLLECTION_NAME}' and ingesting {len(chunked_docs)} chunks...")

    embeddings = OpenAIEmbeddings(
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        model="text-embedding-3-small",
        chunk_size=200
    )

    WeaviateVectorStore.from_documents(
        client=client,
        documents=chunked_docs,
        index_name=COLLECTION_NAME,
        text_key="text",
        embedding=embeddings
    )
    print("Ingestion complete.")

    orion_collection = client.collections.get(COLLECTION_NAME)
    response = orion_collection.aggregate.over_all(total_count=True)
    print(f"\nVerification: Total objects in '{COLLECTION_NAME}': {response.total_count}")

    client.close()
    print("Weaviate client closed.")


if __name__ == "__main__":
    main()