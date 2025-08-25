# libs/orion_engine.py
import os
import weaviate
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import OpenAIEmbeddings


from langchain_weaviate import WeaviateVectorStore
# ---------------------------------

from .llm_gateway.gateway import ModelGateway
from .router.router import Router

class OrionEngine:
    """
    Encapsulates the entire logic for the Orion RAG system.
    Initializes all components and provides a single entry point for queries.
    """
    def __init__(self):
        print("Initializing Orion Engine...")
        from dotenv import load_dotenv
        load_dotenv()

        self.gateway = ModelGateway()
        self.router = Router()
        self.client = weaviate.connect_to_local()
        self.embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
        self.collection_name = "Orion"

        self._build_retriever()
        print("Orion Engine is ready.")

    def _build_retriever(self):
        # --- THIS IS THE FIX (PART 2) ---
        # We now call the class directly by its name, not via the weaviate module.
        vectorstore = WeaviateVectorStore(
            client=self.client, index_name=self.collection_name, text_key="text"
        )
        # ---------------------------------
        
        def hybrid_retriever_function(query: str):
            query_vector = self.embeddings.embed_query(query)
            collection = self.client.collections.get(self.collection_name)
            response = collection.query.hybrid(
                query=query, alpha=0.5, limit=4, vector=query_vector
            )
            return [Document(page_content=obj.properties.get("text", ""), metadata=obj.properties) for obj in response.objects]
        self.retriever = RunnableLambda(hybrid_retriever_function)

    def query(self, query: str):
        """
        Processes a query through the smart RAG pipeline and streams the response.
        """
        print(f"Processing query: '{query}'")
        chosen_provider = self.router.route(query)
        llm = self.gateway.clients.get(chosen_provider)

        if not llm:
            raise ValueError(f"Provider '{chosen_provider}' is not available.")

        prompt = ChatPromptTemplate.from_template(
            "Context: {context}\n\nQuestion: {question}\n\nHelpful Answer:"
        )
        
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        rag_chain = (
            {"context": self.retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )
        
        return rag_chain.stream(query)

    def close(self):
        """Closes the Weaviate client connection."""
        self.client.close()