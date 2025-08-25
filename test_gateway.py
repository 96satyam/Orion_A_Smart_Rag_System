# test_gateway.py

from dotenv import load_dotenv
from libs.llm_gateway.gateway import ModelGateway

def main():
    """
    Tests the ModelGateway's ability to switch between different LLM providers.
    """
    print("--- Starting Model Gateway Test ---")
    load_dotenv()
    
    # Initialize our single gateway object
    gateway = ModelGateway()
    
    # Check if any clients were actually loaded
    if not gateway.clients:
        print("No clients available to test. Exiting.")
        return
        
    test_prompt = "What is the theory of relativity in one simple sentence?"
    
    # --- Test 1: Groq ---
    if "groq" in gateway.clients:
        print("\n--- Querying Groq ---")
        try:
            response = gateway.generate("groq", test_prompt)
            print("Groq's Response:")
            print(response)
        except Exception as e:
            print(f"Error querying Groq: {e}")
            
    # --- Test 2: OpenAI ---
    if "openai" in gateway.clients:
        print("\n--- Querying OpenAI ---")
        try:
            response = gateway.generate("openai", test_prompt)
            print("OpenAI's Response:")
            print(response)
        except Exception as e:
            print(f"Error querying OpenAI: {e}")
            
    print("\n--- Model Gateway Test Complete ---")


if __name__ == "__main__":
    main()