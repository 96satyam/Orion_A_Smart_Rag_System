# libs/router/classifier.py

def predict_complexity(query: str) -> str:
    """
    Predicts query complexity using a refined, rule-based heuristic.
    This serves as a stand-in for a machine-learned model.

    Args:
        query (str): The input user query.

    Returns:
        str: The predicted complexity label ('simple', 'medium', 'complex', 'critical').
    """
    query = query.lower()
    word_count = len(query.split())

    # Define keywords that suggest higher complexity
    critical_keywords = ["analyze", "compliance", "implications", "mitigate", "risk"]
    complex_keywords = ["compare", "contrast", "explain", "detail", "differentiators"]
    
    # --- Refined Rules ---
    # Rule for 'critical': Long questions or specific analytical keywords
    if any(keyword in query for keyword in critical_keywords) or word_count > 15:
        return "critical"
    
    # Rule for 'complex': Explanatory keywords or moderately long questions
    if any(keyword in query for keyword in complex_keywords) or word_count > 9:
        return "complex"
        
    # Rule for 'simple': Short, direct questions, often starting with "what is"
    # Our test queries are a bit longer, so we will use 'medium' as a default for them.
    if word_count <= 9:
         return "simple" # Let's make this the new threshold for simple queries

    # Default to 'medium' if none of the above match
    return "medium"