import fitz  # PyMuPDF
from typing import List
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter


def ingest_local_pdf(file_path: str) -> List[Document]:
    """
    Ingests a local PDF file, extracting text from each page and
    transforming it into a standardized Document object.

    Args:
        file_path (str): The local path to the PDF file.

    Returns:
        List[Document]: A list of Document objects, one for each page.
    """
    # Use a try-except block for robust error handling.
    # This prevents the whole program from crashing if one file is corrupt.
    try:
        pdf_document = fitz.open(file_path)
    except Exception as e:
        print(f"Error opening or reading PDF file: {e}")
        return []

    docs = []
    # Loop through each page of the PDF.
    for page_num, page in enumerate(pdf_document):
        # Extract the raw text from the page.
        text = page.get_text()
        
        # We only create a Document if the page actually contains text.
        if text:
            # Create the metadata dictionary. This is CRITICAL.
            # It allows us to trace any piece of text back to its exact origin.
            metadata = {
                "source": file_path,
                "page": page_num + 1  # We use page_num + 1 for human-readability (pages start at 1)
            }
            # Create the LangChain Document object.
            doc = Document(page_content=text, metadata=metadata)
            docs.append(doc)

    print(f"Successfully ingested {len(docs)} pages from {file_path}")
    return docs


def chunk_documents(documents: List[Document]) -> List[Document]:
    """
    Splits a list of large documents into smaller, more manageable chunks.

    Args:
        documents (List[Document]): The list of Document objects to be chunked.

    Returns:
        List[Document]: A new, longer list of chunked Document objects.
    """
    print(f"--- Chunking {len(documents)} document(s) ---")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True # Adds the character start index of the chunk in the original document
    )
    
    chunked_documents = text_splitter.split_documents(documents)
    
    print(f"Successfully chunked into {len(chunked_documents)} smaller documents.")
    return chunked_documents