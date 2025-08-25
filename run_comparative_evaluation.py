# run_comparative_evaluation.py
import os
import pandas as pd
from dotenv import load_dotenv

# Import all our project components
from libs.llm_gateway.gateway import ModelGateway
from libs.router.router import Router
from libs.eval.harness import EvaluationHarness
from langchain_community.document_loaders import TextLoader
from langchain_weaviate import WeaviateVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import weaviate
from langchain_core.documents import Document

# --- Configuration ---
DEVSET_FILE = "data/devset.jsonl"
COLLECTION_NAME = "OrionEval" # Use the same collection as before

def get_retriever(client, embeddings):
    # (Identical retriever logic from our previous script)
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
    
    # --- 1. Initialize all common components ---
    gateway = ModelGateway()
    router = Router()
    client = weaviate.connect_to_local()
    embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
    retriever = get_retriever(client, embeddings)
    prompt = ChatPromptTemplate.from_template(
        "Context: {context}\n\nQuestion: {question}\n\nAnswer:"
    )
    
    # --- 2. Define the two chains to be compared ---

    # A) The Baseline Chain (always uses OpenAI)
    baseline_llm = gateway.clients["openai"]
    baseline_rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | baseline_llm
        | StrOutputParser()
    )

    # B) The Smart Router Chain (dynamically selects the LLM)
    # We wrap the routing and generation logic in a single function
    # to make it compatible with our evaluation harness.
    def smart_rag_chain_logic(query: str) -> str:
        chosen_provider = router.route(query)
        llm = gateway.clients.get(chosen_provider)
        
        # Construct the chain with the dynamically chosen LLM
        dynamic_chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )
        return dynamic_chain.invoke(query)

    smart_rag_chain = RunnableLambda(smart_rag_chain_logic)

    # --- 3. Run the Evaluation for both chains ---
    print("\n--- Initializing Evaluation Harness ---")
    judge_llm = gateway.clients["openai"] # Use the best model as the judge
    harness = EvaluationHarness(rag_chain=None, judge_llm=judge_llm) # rag_chain will be set per run

    print("\n--- Evaluating Baseline (All OpenAI) Pipeline ---")
    harness.rag_chain = baseline_rag_chain
    baseline_results = harness.run(DEVSET_FILE, llm_provider="openai")

    print("\n--- Evaluating Smart Router Pipeline ---")
    harness.rag_chain = smart_rag_chain
    # We must pass the provider as 'openai' to enable cost tracking for the steps
    # that *do* use OpenAI. The harness will correctly attribute zero cost to Groq steps.
    smart_router_results = harness.run(DEVSET_FILE, llm_provider="openai")
    
    # --- 4. Calculate and Display the Final Comparison ---
    baseline_summary = {
        "Avg Correctness": baseline_results["correctness_score"].mean(),
        "Total Cost (USD)": baseline_results["cost_usd"].sum(),
        "Avg Latency (s)": baseline_results["latency_s"].mean()
    }

    smart_summary = {
        "Avg Correctness": smart_router_results["correctness_score"].mean(),
        "Total Cost (USD)": smart_router_results["cost_usd"].sum(),
        "Avg Latency (s)": smart_router_results["latency_s"].mean()
    }
    
    summary_df = pd.DataFrame({
        "Baseline (All OpenAI)": baseline_summary,
        "Smart Router": smart_summary
    })

    print("\n\n" + "="*50)
    print("           PERFORMANCE & COST COMPARISON")
    print("="*50)
    display(summary_df.round(4))
    print("="*50)

    # Calculate and print savings
    cost_saved = baseline_summary["Total Cost (USD)"] - smart_summary["Total Cost (USD)"]
    latency_reduction = baseline_summary["Avg Latency (s)"] - smart_summary["Avg Latency (s)"]
    print(f"\nCost Saving: ${cost_saved:.6f}")
    print(f"Average Latency Reduction: {latency_reduction:.2f}s")
    
    client.close()

if __name__ == "__main__":
    from IPython.display import display
    main()