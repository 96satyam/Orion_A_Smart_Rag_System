# libs/llm_gateway/gateway.py

import os
from typing import Any, Dict

# Import the specific chat model classes we want to support
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
# from langchain_community.chat_models import ChatOllama # Placeholder for future local models

class ModelGateway:
    """
    A unified gateway to interact with multiple LLM providers.
    This class abstracts away the specific details of each provider's client,
    providing a single, consistent interface for text generation.
    """
    def __init__(self):
        """
        Initializes the gateway by pre-loading all available clients.
        It reads API keys from environment variables.
        """
        self.clients: Dict[str, Any] = {}
        self._initialize_clients()
        print("ModelGateway initialized with available clients.")

    def _initialize_clients(self):
        """
        Initializes clients for all supported providers if their respective
        API keys are found in the environment variables.
        """
        # Initialize Groq client
        if os.getenv("GROQ_API_KEY"):
            self.clients["groq"] = ChatGroq(
                groq_api_key=os.getenv("GROQ_API_KEY"),
                model_name="llama-3.3-70b-versatile",
                temperature=0
            )
            print("- Groq client ready.")
        
        # Initialize OpenAI client
        if os.getenv("OPENAI_API_KEY"):
            self.clients["openai"] = ChatOpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                model="gpt-4-turbo",
                temperature=0,
                max_tokens=1024
            )
            print("- OpenAI client ready.")
            
        # Placeholder for local models via Ollama
        # self.clients["ollama"] = ChatOllama(model="llama3:8b")
        
        if not self.clients:
            print("Warning: No LLM clients were initialized. Please check your .env file for API keys.")

    def generate(self, provider: str, prompt: str) -> str:
        """
        Generates text using the specified provider.

        Args:
            provider (str): The name of the provider (e.g., 'openai', 'groq').
            prompt (str): The input prompt for the model.

        Returns:
            str: The generated text content.
        """
        if provider not in self.clients:
            raise ValueError(
                f"Provider '{provider}' is not available or failed to initialize. "
                f"Available providers: {list(self.clients.keys())}"
            )
        
        llm_client = self.clients[provider]
        response = llm_client.invoke(prompt)
        return response.content