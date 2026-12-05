"""
Alternative RAG Chatbot Implementation
======================================
This version uses different LLM providers and vector stores for flexibility.
Supports: OpenAI, Azure OpenAI, Google Gemini, Ollama (local), and FAISS vector store.
"""

import os
from pathlib import Path
from typing import List, Optional
from enum import Enum

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

# Set OPENAI_CHAT_MODEL / OPENAI_EMBEDDING_MODEL in .env to use other models or deployments
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-3.5-turbo")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-ada-002")

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    UnstructuredWordDocumentLoader,
)
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser


class LLMProvider(Enum):
    OPENAI = "openai"
    AZURE_OPENAI = "azure_openai"
    GEMINI = "gemini"
    OLLAMA = "ollama"


class RAGChatbotAdvanced:
    """
    Advanced RAG Chatbot with support for multiple LLM providers.
    """
    
    def __init__(
        self,
        documents_dir: str = "./documents",
        vectorstore_path: str = "./vectorstore_faiss",
        llm_provider: LLMProvider = LLMProvider.OPENAI,
        model_name: str = OPENAI_CHAT_MODEL,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        memory_k: int = 5  # Number of conversation turns to remember
    ):
        self.documents_dir = Path(documents_dir)
        self.vectorstore_path = vectorstore_path
        self.llm_provider = llm_provider
        self.model_name = model_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.memory_k = memory_k
        
        self.vectorstore = None
        self.embeddings = None
        self.llm = None
        self.retriever = None
        self.chat_history: List[HumanMessage | AIMessage] = []
    
    def _get_llm(self):
        """Get the appropriate LLM based on provider."""
        
        if self.llm_provider == LLMProvider.OPENAI:
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                model_name=self.model_name,
                temperature=0.7
            )
        
        elif self.llm_provider == LLMProvider.AZURE_OPENAI:
            from langchain_openai import AzureChatOpenAI
            return AzureChatOpenAI(
                deployment_name=os.environ.get("AZURE_DEPLOYMENT_NAME"),
                openai_api_version=os.environ.get("AZURE_API_VERSION", "2024-02-15-preview"),
                temperature=0.7
            )
        
        elif self.llm_provider == LLMProvider.GEMINI:
            from langchain_google_genai import ChatGoogleGenerativeAI
            return ChatGoogleGenerativeAI(
                model=self.model_name or "gemini-1.5-flash",  # or "gemini-1.5-pro", "gemini-pro"
                temperature=0.7,
                google_api_key=os.environ.get("GOOGLE_API_KEY")
            )
        
        elif self.llm_provider == LLMProvider.OLLAMA:
            from langchain_community.llms import Ollama
            return Ollama(
                model=self.model_name,  # e.g., "llama2", "mistral"
                temperature=0.7
            )
        
        else:
            raise ValueError(f"Unsupported LLM provider: {self.llm_provider}")
    
    def _get_embeddings(self):
        """Get embeddings based on the LLM provider."""
        
        if self.llm_provider in [LLMProvider.OPENAI, LLMProvider.AZURE_OPENAI]:
            from langchain_openai import OpenAIEmbeddings
            
            if self.llm_provider == LLMProvider.AZURE_OPENAI:
                return OpenAIEmbeddings(
                    deployment=os.environ.get("AZURE_EMBEDDING_DEPLOYMENT"),
                    openai_api_version=os.environ.get("AZURE_API_VERSION", "2024-02-15-preview"),
                )
            return OpenAIEmbeddings(model=OPENAI_EMBEDDING_MODEL)
        
        elif self.llm_provider == LLMProvider.GEMINI:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            return GoogleGenerativeAIEmbeddings(
                model="models/embedding-001",
                google_api_key=os.environ.get("GOOGLE_API_KEY")
            )
        
        elif self.llm_provider == LLMProvider.OLLAMA:
            from langchain_community.embeddings import OllamaEmbeddings
            return OllamaEmbeddings(model=self.model_name)
        
        else:
            raise ValueError(f"Unsupported embedding provider: {self.llm_provider}")
    
    def load_documents(self) -> List[Document]:
        """Load documents from the documents directory."""
        documents = []
        
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        
        # Load different file types
        loaders = {
            "*.txt": TextLoader,
            "*.pdf": PyPDFLoader,
            "*.docx": UnstructuredWordDocumentLoader,
        }
        
        for pattern, loader_class in loaders.items():
            for file_path in self.documents_dir.glob(f"**/{pattern}"):
                try:
                    if loader_class == TextLoader:
                        loader = loader_class(str(file_path), encoding="utf-8")
                    else:
                        loader = loader_class(str(file_path))
                    documents.extend(loader.load())
                    print(f"✓ Loaded: {file_path.name}")
                except Exception as e:
                    print(f"✗ Error loading {file_path.name}: {e}")
        
        return documents
    
    def process_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        return splitter.split_documents(documents)
    
    def create_vectorstore(self, chunks: List[Document]):
        """Create FAISS vector store from document chunks."""
        self.embeddings = self._get_embeddings()
        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        
        # Save the vector store
        self.vectorstore.save_local(self.vectorstore_path)
        print(f"Vector store saved to {self.vectorstore_path}")
    
    def load_vectorstore(self) -> bool:
        """Load existing vector store if available."""
        if os.path.exists(self.vectorstore_path):
            self.embeddings = self._get_embeddings()
            self.vectorstore = FAISS.load_local(
                self.vectorstore_path,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            print("Vector store loaded successfully")
            return True
        return False
    
    def initialize(self, force_rebuild: bool = False) -> bool:
        """Initialize the chatbot."""
        
        # Try to load existing vector store
        if not force_rebuild and self.load_vectorstore():
            pass
        else:
            # Build from documents
            documents = self.load_documents()
            if not documents:
                print("No documents found!")
                return False
            
            chunks = self.process_documents(documents)
            print(f"Created {len(chunks)} chunks from {len(documents)} documents")
            
            self.create_vectorstore(chunks)
        
        # Create LLM and retriever
        self.llm = self._get_llm()
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 4})
        
        return True
    
    def ask(self, question: str) -> dict:
        """Ask a question and get an answer using LCEL."""
        if not self.retriever or not self.llm:
            return {"error": "Chatbot not initialized"}
        
        # Retrieve relevant documents
        docs = self.retriever.invoke(question)
        context = "\n\n".join([doc.page_content for doc in docs])
        
        # Format chat history
        history_text = ""
        for msg in self.chat_history[-self.memory_k * 2:]:
            if isinstance(msg, HumanMessage):
                history_text += f"Human: {msg.content}\n"
            else:
                history_text += f"Assistant: {msg.content}\n"
        
        # Create prompt
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful assistant that answers questions based on the provided context.
            Use the context to answer the question. If you cannot find the answer in the context, say so.
            
            Context:
            {context}
            
            Previous conversation:
            {history}"""),
            ("human", "{question}")
        ])
        
        # Create chain and invoke
        chain = prompt | self.llm | StrOutputParser()
        answer = chain.invoke({
            "context": context,
            "history": history_text,
            "question": question
        })
        
        # Update chat history
        self.chat_history.append(HumanMessage(content=question))
        self.chat_history.append(AIMessage(content=answer))
        
        return {
            "answer": answer,
            "sources": [
                {
                    "content": doc.page_content[:300],
                    "source": doc.metadata.get("source", "Unknown")
                }
                for doc in docs
            ]
        }
    
    def add_documents(self, new_documents: List[Document]):
        """Add new documents to the existing vector store."""
        if not self.vectorstore:
            raise ValueError("Vector store not initialized")
        
        chunks = self.process_documents(new_documents)
        self.vectorstore.add_documents(chunks)
        self.vectorstore.save_local(self.vectorstore_path)
        print(f"Added {len(chunks)} new chunks to vector store")


# ============================================================================
# Usage Examples
# ============================================================================

def example_openai():
    """Example using OpenAI."""
    chatbot = RAGChatbotAdvanced(
        documents_dir="./documents",
        llm_provider=LLMProvider.OPENAI,
        model_name=OPENAI_CHAT_MODEL
    )
    
    if chatbot.initialize():
        response = chatbot.ask("What is the remote work policy?")
        print(f"Answer: {response['answer']}")


def example_ollama():
    """Example using local Ollama (e.g., Llama 2)."""
    chatbot = RAGChatbotAdvanced(
        documents_dir="./documents",
        llm_provider=LLMProvider.OLLAMA,
        model_name="llama2"  # or "mistral", "codellama", etc.
    )
    
    if chatbot.initialize():
        response = chatbot.ask("What benefits do employees get?")
        print(f"Answer: {response['answer']}")


def example_azure():
    """Example using Azure OpenAI."""
    # Set environment variables first:
    # AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, 
    # AZURE_DEPLOYMENT_NAME, AZURE_EMBEDDING_DEPLOYMENT
    
    chatbot = RAGChatbotAdvanced(
        documents_dir="./documents",
        llm_provider=LLMProvider.AZURE_OPENAI,
        model_name="gpt-4"
    )
    
    if chatbot.initialize():
        response = chatbot.ask("Tell me about CloudSync Pro pricing")
        print(f"Answer: {response['answer']}")


def example_gemini():
    """Example using Google Gemini."""
    # Set environment variable first:
    # GOOGLE_API_KEY=your-google-api-key
    
    chatbot = RAGChatbotAdvanced(
        documents_dir="./documents",
        llm_provider=LLMProvider.GEMINI,
        model_name="gemini-1.5-flash"  # or "gemini-1.5-pro", "gemini-pro"
    )
    
    if chatbot.initialize():
        response = chatbot.ask("What is the remote work policy?")
        print(f"Answer: {response['answer']}")


if __name__ == "__main__":
    # Default to OpenAI example
    example_openai()
