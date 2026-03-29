import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.retrievers import BM25Retriever, EnsembleRetriever
import google.generativeai as genai

# Load environment variables
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

class HybridRAGSystem:
    """
    A Hybrid Retrieval-Augmented Generation system that combines:
    - Vector similarity search (using Chroma + HuggingFace embeddings)
    - Keyword search (using BM25)
    - Generation (using Google's Gemini)
    """

    def __init__(self, api_key: str, model_name: str = "gemini-2.0-flash"):
        """
        Initialize the RAG system.

        Args:
            api_key: Google Gemini API key
            model_name: Name of the Gemini model to use
        """
        # Configure Gemini
        genai.configure(api_key=api_key)
        self.model_name = model_name
        self.embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")
        self.vectorstore = None
        self.retriever = None

    def load_and_process_documents(self, file_path: str, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Load and process documents from a PDF file.

        Args:
            file_path: Path to the PDF file
            chunk_size: Size of document chunks
            chunk_overlap: Overlap between chunks
        """
        # Load PDF
        loader = PyPDFLoader(file_path)
        docs = loader.load()
         # Normalize text to lowercase to avoid case sensitivity issues in BM25
        for doc in docs:
          doc.page_content = doc.page_content.lower()

        # Split documents
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        self.chunks = splitter.split_documents(docs)

        # Create vector store
        self.vectorstore = Chroma.from_documents(
            documents=self.chunks,
            embedding=self.embeddings
        )

        # Create retrievers
        vector_retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})
        keyword_retriever = BM25Retriever.from_documents(self.chunks)
        keyword_retriever.k = 3

        # Combine retrievers
        self.retriever = EnsembleRetriever(
            retrievers=[vector_retriever, keyword_retriever],
            weights=[0.7, 0.3]  # Adjust weights as needed
        )

    def generate_response(self, query: str) -> str:
        """
        Generate a response to a query using the RAG system.

        Args:
            query: The user's question

        Returns:
            The generated answer
        """
        if not self.retriever:
            raise ValueError("Documents not loaded. Call load_and_process_documents() first.")

        # Retrieve relevant documents
        docs = self.retriever.get_relevant_documents(query.lower())

        # Format context
        context = "\n\n".join([doc.page_content for doc in docs])

        # Generate response
        model = genai.GenerativeModel(self.model_name)
        prompt = f"""
        You are a helpful AI assistant. Answer the user's question using only the provided context.
        If the context doesn't contain the answer, say "I don't have enough information to answer that."

        Question: {query}

        Context: {context}

        Answer:
        """

        response = model.generate_content(prompt)
        return response.text
