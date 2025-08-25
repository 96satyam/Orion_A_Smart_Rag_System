# run_evaluation.py
import os
import pandas as pd
from dotenv import load_dotenv

# Import all our project components
from libs.llm_gateway.gateway import ModelGateway
from libs.eval.harness import EvaluationHarness
from libs.rag.ingestion import chunk_documents
from langchain_community.document_loaders import TextLoader
from langchain_weaviate import WeaviateVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import weaviate
from langchain_core.documents import Document

# Configuration
KNOWLEDGE_FILE = "data/project_orion_knowledge_base.txt"
DEVSET_FILE = "data/devset.jsonl"
COLLECTION_NAME = "OrionEval"
LLM_PROVIDER_TO_TEST = "openai"

def get_retriever(client, embeddings):
    """Builds and returns the retriever component."""
    vectorstore = WeaviateVectorStore(
        client=client, index_name=COLLECTION_NAME, text_key="text"
    )
    def hybrid_retriever_function(query: str):
        query_vector = embeddings.embed_query(query)
        collection = client.collections.get(COLLECTION_NAME)
        response = collection.query.hybrid(
            query=query, alpha=0.5, limit=3, vector=query_vector
        )
        return [Document(page_content=obj.properties.get("text", ""), metadata=obj.properties) for obj in response.objects]
        
    return RunnableLambda(hybrid_retriever_function)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def main():
    load_dotenv()
    
    # --- 1. Ingest Data (Idempotent) ---
    client = weaviate.connect_to_local()
    embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))

    if client.collections.exists(COLLECTION_NAME):
        print(f"Collection '{COLLECTION_NAME}' already exists. Re-using it for evaluation.")
    else:
        print(f"Ingesting knowledge from '{KNOWLEDGE_FILE}'...")
        documents = TextLoader(KNOWLEDGE_FILE).load()
        chunked_docs = chunk_documents(documents)
        
        # --- THIS IS THE FIX ---
        # We now use keyword arguments for all parameters to avoid ambiguity.
        WeaviateVectorStore.from_documents(
            documents=chunked_docs,
            embedding=embeddings,
            client=client,
            index_name=COLLECTION_NAME
        )
        # -----------------------
        print("Ingestion complete.")
        
    # --- 2. Build the RAG Chain to Evaluate ---
    gateway = ModelGateway()
    llm_to_evaluate = gateway.clients[LLM_PROVIDER_TO_TEST]
    retriever = get_retriever(client, embeddings)
    
    prompt = ChatPromptTemplate.from_template(
        "Context: {context}\n\nQuestion: {question}\n\nAnswer:"
    )
    
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm_to_evaluate
        | StrOutputParser()
    )
    print(f"RAG chain built to evaluate provider: '{LLM_PROVIDER_TO_TEST}'")
    
    # --- 3. Run the Evaluation ---
    judge_llm = gateway.clients["openai"]
    harness = EvaluationHarness(rag_chain=rag_chain, judge_llm=judge_llm)
    results_df = harness.run(DEVSET_FILE, llm_provider=LLM_PROVIDER_TO_TEST)

    # --- 4. Display Report ---
    print("\n\n--- EVALUATION REPORT ---")
    pd.set_option('display.max_colwidth', 60)
    display(results_df[["question", "latency_s", "cost_usd", "correctness_score"]])
    results_df.to_csv("data/evaluation_report.csv", index=False)
    print("\nReport saved to data/evaluation_report.csv")
    
    client.close()

if __name__ == "__main__":
    from IPython.display import display
    main()