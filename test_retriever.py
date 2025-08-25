# test_retriever.py
import os
from typing import List
from dotenv import load_dotenv
import weaviate
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

def main():
    """
    Tests the retrieval component of the RAG pipeline by performing a
    hybrid search against the populated Weaviate database.
    """
    print("--- Starting Retriever Test ---")
    load_dotenv()

    # Check for the API key
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY not found in .env file.")

    # 1. Connect to Weaviate and initialize the embedding client
    try:
        client = weaviate.connect_to_local()
        embeddings_client = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
        collection_name = "Orion"
        print("Successfully connected to Weaviate.")
    except Exception as e:
        print(f"Failed to connect to Weaviate or initialize embeddings: {e}")
        return

    # 2. Define our robust, client-side embedding hybrid retriever logic
    def hybrid_search(query: str) -> List[Document]:
        """
        Performs a hybrid search by generating the query vector on the client-side
        and passing it to Weaviate.
        """
        print(f"\nPerforming hybrid search for query: '{query}'")
        
        # Generate the vector for the query on the client side
        query_vector = embeddings_client.embed_query(query)
        
        collection = client.collections.get(collection_name)
        
        # Perform the native hybrid query, passing in the pre-computed vector
        response = collection.query.hybrid(
            query=query,          # The text is used for the keyword (BM25) part
            alpha=0.5,            # Balance between keyword and vector search
            limit=4,              # Retrieve the top 4 results
            vector=query_vector   # The vector is used for the semantic part
        )
        
        # Reconstruct LangChain Documents from the raw response
        docs = []
        for obj in response.objects:
            metadata = {
                "source": obj.properties.get("source", "N/A"),
                "page": obj.properties.get("page", 0)
            }
            docs.append(Document(page_content=obj.properties.get("text", ""), metadata=metadata))
            
        return docs

    # 3. Execute a test query
    # IMPORTANT: Change this query to something relevant to the PDF you ingested.
    test_query = "What is the main idea or conclusion of the book" 
    
    retrieved_docs = hybrid_search(test_query)

    # 4. Print the results
    print("\n--- Retrieval Results ---")
    if not retrieved_docs:
        print("No documents found.")
    else:
        for i, doc in enumerate(retrieved_docs):
            print(f"\n--- Document {i+1} ---")
            print(f"Source: {doc.metadata.get('source', 'N/A')}, Page: {doc.metadata.get('page', 'N/A')}")
            print("Content:")
            print(doc.page_content)
            print("-" * 20)

    # Clean up
    client.close()
    print("\nWeaviate client closed.")


if __name__ == "__main__":
    main()