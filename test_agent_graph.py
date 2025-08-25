# test_agent_graph.py
import os
from dotenv import load_dotenv
import weaviate
from langchain_openai import OpenAIEmbeddings
from langchain_groq import ChatGroq
from functools import partial

# Import all agent components
from libs.agents.graph import workflow
from libs.agents.nodes import Researcher, researcher_node, Analyst, analyst_node, Referee, referee_node

def main():
    print("--- Testing the Full Agent Graph (Researcher -> Analyst -> Referee) ---")
    load_dotenv()

    # --- 1. Initialize Components ---
    client = weaviate.connect_to_local()
    embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
    llm = ChatGroq(groq_api_key=os.getenv("GROQ_API_KEY"), model_name="llama3-70b-8192")
    
    researcher = Researcher(client, embeddings)
    analyst = Analyst(llm)
    referee = Referee(llm)

    # --- 2. Bind components to their node functions ---
    bound_researcher_node = partial(researcher_node, researcher=researcher)
    bound_analyst_node = partial(analyst_node, analyst=analyst)
    bound_referee_node = partial(referee_node, referee=referee)

    # --- 3. Build the graph ---
    workflow.add_node("researcher", bound_researcher_node)
    workflow.add_node("analyst", bound_analyst_node)
    workflow.add_node("referee", bound_referee_node)
    
    workflow.set_entry_point("researcher")
    
    # Define the sequence of work: Researcher -> Analyst -> Referee -> End
    workflow.add_edge("researcher", "analyst")
    workflow.add_edge("analyst", "referee")
    workflow.add_edge("referee", "__end__")
    
    app = workflow.compile()
    print("Full agent graph compiled successfully.")

    # --- 4. Run the graph ---
    query = "Explain the planning fallacy."
    initial_state = {"query": query}
    
    print(f"\nInvoking graph with query: '{query}'")
    final_state = app.invoke(initial_state)

    # --- 5. Print the final answer ---
    print("\n" + "="*50)
    print("--- FINAL ANSWER ---")
    print("="*50)
    print(final_state.get('final_answer'))
    print("="*50)
    
    client.close()

if __name__ == "__main__":
    main()