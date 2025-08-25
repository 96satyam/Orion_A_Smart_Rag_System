# libs/agents/graph.py

from typing import List, TypedDict, Optional
from langchain_core.documents import Document
from langgraph.graph import StateGraph

class AgentState(TypedDict):
    """
    Represents the shared state of our multi-agent system.
    This is the "whiteboard" that all agents will read from and write to.
    """
    query: str
    research_findings: Optional[List[Document]]
    analysis: Optional[str]
    final_answer: Optional[str]

# --- THIS IS THE FIX ---
# We define the empty graph blueprint here.
# All the logic for adding nodes and edges will be handled in our
# main application script, not in this definition file.
workflow = StateGraph(AgentState)
# -----------------------