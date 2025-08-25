# run_rag_query.py
import os
from typing import List
from dotenv import load_dotenv

import weaviate
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import OpenAIEmbeddings
from langchain_groq import ChatGroq

def main():
    """
    Executes a full, end-to-end RAG query against the local Weaviate DB.
    """
    print("--- Starting End-to-End RAG Query ---")
    load_dotenv()

    # --- 1. Initialize Clients ---
    try:
        client = weaviate.connect_to_local()
        embeddings_client = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
        llm = ChatGroq(groq_api_key=os.getenv("GROQ_API_KEY"), model_name="llama-3.3-70b-versatile")
        collection_name = "Orion"
        print("All clients initialized successfully.")
    except Exception as e:
        print(f"Failed to initialize clients: {e}")
        return

    # --- 2. Define the Retriever ---
    # This is our robust, client-side embedding retriever from the last lesson.
    def hybrid_retriever_function(query: str) -> List[Document]:
        query_vector = embeddings_client.embed_query(query)
        collection = client.collections.get(collection_name)
        response = collection.query.hybrid(
            query=query, alpha=0.5, limit=4, vector=query_vector
        )
        docs = []
        for obj in response.objects:
            metadata = {
                "source": obj.properties.get("source", "N/A"),
                "page": obj.properties.get("page", 0)
            }
            docs.append(Document(page_content=obj.properties.get("text", ""), metadata=metadata))
        return docs
    
    retriever = RunnableLambda(hybrid_retriever_function)
    
    # --- 3. Define the Prompt Template ---
    template = """You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. Keep the answer concise and based only on the provided context.

Context: {context}

Question: {question}

Helpful Answer:"""
    prompt = ChatPromptTemplate.from_template(template)

    # --- 4. Define a Helper Function to Format Documents ---
    def format_docs(docs: list[Document]) -> str:
        return "\n\n".join(doc.page_content for doc in docs)

    # --- 5. Construct the RAG Chain using LCEL ---
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    print("RAG chain constructed.")

    # --- 6. Execute the Query ---
    # IMPORTANT: Change this query to be relevant to your ingested document.
    test_query = "What is the difference between a cash discount and a credit surcharge according to the book?"
    print(f"\nExecuting query: '{test_query}'")

    # We can invoke the chain to get the final answer directly.
    # final_answer = rag_chain.invoke(test_query)
    # print("\n--- Final Answer ---")
    # print(final_answer)

    # Or, we can stream the response for a better user experience.
    print("\n--- Streaming Final Answer ---")
    for chunk in rag_chain.stream(test_query):
        print(chunk, end="", flush=True)
    print("\n" + "-"*30)

    # Clean up
    client.close()
    print("Weaviate client closed.")


if __name__ == "__main__":
    main()