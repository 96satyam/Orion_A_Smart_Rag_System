# test_pipeline_step1.py

from libs.rag.ingestion import ingest_local_pdf, chunk_documents

# --- IMPORTANT ---
# Make sure you have a sample PDF in your 'data' folder.
# Replace 'sample_document.pdf' with the name of your file.
PDF_PATH = "data/book.pdf"

def main():
    print("--- Starting Data Preparation Pipeline Test ---")
    
    # Step 1: Ingest the PDF
    documents = ingest_local_pdf(PDF_PATH)
    
    if not documents:
        print("Ingestion failed. Exiting.")
        return
        
    # Step 2: Chunk the documents
    chunked_docs = chunk_documents(documents)
    
    # Step 3: Print a verification report
    print("\n--- Verification Report ---")
    print(f"Original number of documents (pages): {len(documents)}")
    print(f"Number of documents after chunking: {len(chunked_docs)}")
    
    print("\n--- Sample of First Chunk ---")
    print(f"Content Preview: {chunked_docs[0].page_content[:250]}...")
    # Note how the original metadata is preserved in the chunk!
    print(f"Metadata: {chunked_docs[0].metadata}")
    print("----------------------------")

if __name__ == "__main__":
    main()