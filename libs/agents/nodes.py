# libs/agents/nodes.py

from typing import List
import weaviate
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq


# Import our graph's state definition
from .graph import AgentState

class Researcher:
    """
    The Researcher agent: responsible for searching the knowledge base.
    """
    def __init__(self, client: weaviate.Client, embeddings_client: OpenAIEmbeddings):
        self.client = client
        self.embeddings_client = embeddings_client
        self.collection_name = "Orion" # Or your main collection name

    def search(self, query: str) -> List[Document]:
        """
        Performs a robust hybrid search in our Weaviate knowledge base.
        """
        query_vector = self.embeddings_client.embed_query(query)
        collection = self.client.collections.get(self.collection_name)
        
        # We might want to retrieve more documents for an agentic system
        # than for a simple RAG, to give the Analyst more to work with.
        response = collection.query.hybrid(
            query=query,
            alpha=0.5,
            limit=6, # Increased from 4 to 6 for more comprehensive results
            vector=query_vector
        )
        
        docs = []
        for obj in response.objects:
            metadata = {
                "source": obj.properties.get("source", "N/A"),
                "page": obj.properties.get("page", 0)
            }
            docs.append(Document(page_content=obj.properties.get("text", ""), metadata=metadata))
        return docs

# This is the function that will be registered as a node in our graph.
# It takes the current state, performs an action, and returns the update.
def researcher_node(state: AgentState, researcher: Researcher) -> dict:
    """
    The node for the Researcher agent.

    Args:
        state (AgentState): The current state of the graph.
        researcher (Researcher): The Researcher object that performs the search.

    Returns:
        dict: A dictionary with the updated state value.
    """
    print("---  исследователь (Researcher) ---")
    query = state['query']
    print(f"Searching for: {query}")
    
    research_findings = researcher.search(query)
    
    # The dictionary returned here will be used to update the AgentState
    return {"research_findings": research_findings}


class Analyst:
    """
    The Analyst agent: synthesizes research findings into a structured analysis.
    """
    def __init__(self, llm: ChatGroq):
        self.llm = llm

    def analyze(self, query: str, research_findings: List[Document]) -> str:
        """
        Uses an LLM to analyze the findings and produce a structured summary.
        """
        # Create the prompt for the analyst
        prompt = ChatPromptTemplate.from_template(
            """You are a senior research analyst. Your task is to analyze the provided research findings to answer the user's query.
            Synthesize the key points from the documents into a concise, structured analysis.
            Do not provide a direct answer, but rather a summary of the evidence.

            User Query: {query}

            Research Findings:
            -----------------
            {research_findings}
            -----------------

            Your structured analysis:"""
        )
        
        # Helper to format the documents
        def format_docs(docs: list[Document]) -> str:
            return "\n\n".join(f"Source Page {doc.metadata.get('page')}:\n{doc.page_content}" for doc in docs)

        # Create the analysis chain
        analysis_chain = (
            {"query": lambda x: x["query"], "research_findings": lambda x: format_docs(x["research_findings"])}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        return analysis_chain.invoke({"query": query, "research_findings": research_findings})

def analyst_node(state: AgentState, analyst: Analyst) -> dict:
    """
    The node for the Analyst agent.

    Args:
        state (AgentState): The current state of the graph.
        analyst (Analyst): The Analyst object that performs the analysis.

    Returns:
        dict: A dictionary with the updated state value.
    """
    print("--- Аналитик (Analyst) ---")
    analysis = analyst.analyze(state['query'], state['research_findings'])
    print("Analysis complete.")
    return {"analysis": analysis}


class Referee:
    """
    The Referee agent: reviews all work and produces the final answer.
    """
    def __init__(self, llm: ChatGroq):
        self.llm = llm

    def synthesize_answer(self, state: AgentState) -> str:
        """
        Uses an LLM to synthesize the final answer from the analysis and findings.
        """
        prompt = ChatPromptTemplate.from_template(
            """You are the final arbiter, the Referee. Your task is to take the user's original query, the research findings, and the structured analysis to produce a final, high-quality, and concise answer.

            Synthesize the information into a direct and helpful response for the user. Do not simply repeat the analysis; provide a conclusive answer based on it.

            User Query: {query}

            Structured Analysis:
            -----------------
            {analysis}
            -----------------

            Your Final Answer:"""
        )
        
        synthesis_chain = (
            prompt
            | self.llm
            | StrOutputParser()
        )
        
        return synthesis_chain.invoke(state)

def referee_node(state: AgentState, referee: Referee) -> dict:
    """
    The node for the Referee agent.

    Args:
        state (AgentState): The current state of the graph.
        referee (Referee): The Referee object.

    Returns:
        dict: A dictionary with the updated state value.
    """
    print("--- Судья (Referee) ---")
    final_answer = referee.synthesize_answer(state)
    print("Final answer synthesized.")
    return {"final_answer": final_answer}