# test_classifier.py
from libs.router.classifier import predict_complexity

def main():
    print("--- Testing Rule-Based Classifier ---")
    
    queries = [
        "What is RAG?",
        "Summarize the tech stack.",
        "Explain the multi-agent debate system in detail.",
        "Analyze the compliance risks."
    ]
    
    for q in queries:
        complexity = predict_complexity(q)
        print(f"Query: '{q}'\nPredicted Complexity: '{complexity}'\n")

if __name__ == "__main__":
    main()