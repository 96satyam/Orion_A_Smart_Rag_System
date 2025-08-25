# libs/router/router.py

from .classifier import predict_complexity

class Router:
    """
    The main routing engine. It uses a classifier to determine query
    complexity and routes to the appropriate LLM provider based on a
    pre-defined policy.
    """
    def __init__(self):
        # In a more complex system, this might load model artifacts or configs.
        # For our rule-based system, no initialization is needed.
        print("Smart Router initialized.")

    def route(self, query: str) -> str:
        """
        Determines the optimal LLM provider for a given query.

        Args:
            query (str): The input user query.

        Returns:
            str: The name of the chosen provider (e.g., 'groq', 'openai').
        """
        # 1. Classify the query's complexity
        complexity = predict_complexity(query)
        
        # 2. Apply the routing policy
        if complexity == "simple":
            chosen_provider = "groq"
        elif complexity == "medium":
            chosen_provider = "openai"
        elif complexity == "complex":
            chosen_provider = "openai"
        elif complexity == "critical":
            chosen_provider = "openai"
        else:
            # Default fallback
            chosen_provider = "openai"
            
        print(f"Query complexity classified as: '{complexity}'. Routing to provider: '{chosen_provider}'.")
        return chosen_provider