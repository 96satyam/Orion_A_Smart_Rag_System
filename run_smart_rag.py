# run_smart_rag.py
import os
from dotenv import load_dotenv

# Import all our project components
from libs.llm_gateway.gateway import ModelGateway
from libs.router.router import Router
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import OpenAIEmbeddings
import weaviate

# Helper functions from previous lessons
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def main():
    print("--- Running Orion Smart RAG System ---")
    load_dotenv()

    # --- 1. Initialize all core components ---
    gateway = ModelGateway()
    router = Router()
    client = weaviate.connect_to_local()
    embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
    collection_name = "Orion"
    print("\nCore components initialized.")

    # --- 2. Define the Retriever (as a closure) ---
    def hybrid_retriever_function(query: str):
        query_vector = embeddings.embed_query(query)
        collection = client.collections.get(collection_name)
        response = collection.query.hybrid(
            query=query, alpha=0.5, limit=4, vector=query_vector
        )
        return [Document(page_content=obj.properties.get("text", ""), metadata=obj.properties) for obj in response.objects]
    
    retriever = RunnableLambda(hybrid_retriever_function)

    # --- 3. Define the Prompt Template ---
    prompt = ChatPromptTemplate.from_template(
        "Context: {context}\n\nQuestion: {question}\n\nHelpful Answer:"
    )

    # --- 4. Get a query and route it ---
    # Try different queries to see the router in action!
    # test_query = "What is the main idea of the book?" # Should be 'medium' -> openai
    test_query = "What is hindsight bias?"  # Should be 'simple'/'medium'
    
    print(f"\nProcessing query: '{test_query}'")
    chosen_provider = router.route(test_query)
    
    # --- 5. Dynamically select the LLM and build the chain ---
    llm = gateway.clients.get(chosen_provider)
    if not llm:
        print(f"Provider '{chosen_provider}' not available, falling back to default.")
        # Add fallback logic if needed, e.g., pick the first available client
        llm = next(iter(gateway.clients.values()))

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # --- 6. Execute the query and stream the response ---
    print("\n--- Generating Response ---")
    for chunk in rag_chain.stream(test_query):
        print(chunk, end="", flush=True)
    print("\n" + "-"*30)
    
    client.close()
    print("Weaviate client closed.")


if __name__ == "__main__":
    main()