"""
RAG-based Chatbot using LangChain (Modern Version)
===================================================
This solution creates a chatbot that can answer questions based on your 
custom documents (personal or organizational text documents).

Compatible with LangChain 1.x and Python 3.14+
"""

import os
from pathlib import Path
from typing import List, Dict, Any

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

# LangChain imports - using latest package structure
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser


# ============================================================================
# Configuration
# ============================================================================

class Config:
    """Configuration settings for the RAG chatbot."""
    
    DOCUMENTS_DIR = "./documents"
    VECTORSTORE_DIR = "./vectorstore"
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    RETRIEVAL_K = 4
    # Set OPENAI_CHAT_MODEL / OPENAI_EMBEDDING_MODEL in .env to use other models or deployments
    MODEL_NAME = os.getenv("OPENAI_CHAT_MODEL", "gpt-3.5-turbo")
    TEMPERATURE = 0.7
    EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")


# ============================================================================
# Document Loading
# ============================================================================

class DocumentLoader:
    """Handles loading documents from various file formats."""
    
    def __init__(self, documents_dir: str):
        self.documents_dir = Path(documents_dir)
        
    def load_documents(self) -> List[Document]:
        """Load all documents from the specified directory."""
        all_documents = []
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        
        # Load text files
        for file_path in self.documents_dir.glob("**/*.txt"):
            try:
                loader = TextLoader(str(file_path), encoding="utf-8")
                docs = loader.load()
                all_documents.extend(docs)
                print(f"✓ Loaded: {file_path.name}")
            except Exception as e:
                print(f"✗ Error loading {file_path.name}: {e}")
        
        # Load PDF files
        for file_path in self.documents_dir.glob("**/*.pdf"):
            try:
                loader = PyPDFLoader(str(file_path))
                docs = loader.load()
                all_documents.extend(docs)
                print(f"✓ Loaded: {file_path.name} ({len(docs)} pages)")
            except Exception as e:
                print(f"✗ Error loading {file_path.name}: {e}")
        
        print(f"\nTotal documents loaded: {len(all_documents)}")
        return all_documents


# ============================================================================
# Text Splitting
# ============================================================================

class TextSplitter:
    """Handles splitting documents into smaller chunks."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into smaller chunks."""
        chunks = self.splitter.split_documents(documents)
        print(f"Split into {len(chunks)} chunks")
        return chunks


# ============================================================================
# Vector Store
# ============================================================================

class VectorStoreManager:
    """Manages the vector store for document embeddings."""
    
    def __init__(self, persist_directory: str, embedding_model: str = "text-embedding-3-small"):
        self.persist_directory = persist_directory
        self.embeddings = OpenAIEmbeddings(model=embedding_model)
        self.vectorstore = None
    
    def create_vectorstore(self, documents: List[Document]) -> FAISS:
        """Create a new vector store from documents."""
        print("Creating vector store with embeddings...")
        self.vectorstore = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings
        )
        # Save the vector store
        self.vectorstore.save_local(self.persist_directory)
        print("Vector store created!")
        return self.vectorstore
    
    def load_vectorstore(self) -> FAISS:
        """Load an existing vector store."""
        index_file = os.path.join(self.persist_directory, "index.faiss")
        if os.path.exists(index_file):
            print("Loading existing vector store...")
            self.vectorstore = FAISS.load_local(
                self.persist_directory,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            return self.vectorstore
        return None
    
    def get_retriever(self, k: int = 4):
        """Get a retriever from the vector store."""
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized.")
        return self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k}
        )


# ============================================================================
# RAG Chatbot (Modern Implementation)
# ============================================================================

class RAGChatbot:
    """RAG-based chatbot using modern LangChain patterns."""
    
    def __init__(self, config: Config = None):
        self.config = config or Config()
        self.vectorstore_manager = None
        self.llm = None
        self.retriever = None
        self.chat_history: List = []
        
    def initialize(self, force_rebuild: bool = False) -> bool:
        """Initialize the chatbot."""
        
        # Initialize vector store manager
        self.vectorstore_manager = VectorStoreManager(
            persist_directory=self.config.VECTORSTORE_DIR,
            embedding_model=self.config.EMBEDDING_MODEL
        )
        
        # Try to load existing vector store
        vectorstore = None
        if not force_rebuild:
            vectorstore = self.vectorstore_manager.load_vectorstore()
        
        # If no existing vector store, create one
        if vectorstore is None:
            print("Building new vector store from documents...")
            
            loader = DocumentLoader(self.config.DOCUMENTS_DIR)
            documents = loader.load_documents()
            
            if not documents:
                print("\n⚠️  No documents found! Please add documents to the 'documents' folder.")
                return False
            
            splitter = TextSplitter(
                chunk_size=self.config.CHUNK_SIZE,
                chunk_overlap=self.config.CHUNK_OVERLAP
            )
            chunks = splitter.split_documents(documents)
            self.vectorstore_manager.create_vectorstore(chunks)
        
        # Initialize LLM and retriever
        self.llm = ChatOpenAI(
            model=self.config.MODEL_NAME,
            temperature=self.config.TEMPERATURE
        )
        self.retriever = self.vectorstore_manager.get_retriever(k=self.config.RETRIEVAL_K)
        
        print("\n✅ Chatbot initialized successfully!")
        return True
    
    def _format_docs(self, docs: List[Document]) -> str:
        """Format retrieved documents into a string."""
        return "\n\n".join(
            f"[Source: {doc.metadata.get('source', 'Unknown')}]\n{doc.page_content}"
            for doc in docs
        )
    
    def _format_chat_history(self) -> str:
        """Format chat history for the prompt."""
        if not self.chat_history:
            return "No previous conversation."
        
        formatted = []
        for msg in self.chat_history[-6:]:  # Last 3 exchanges
            if isinstance(msg, HumanMessage):
                formatted.append(f"Human: {msg.content}")
            elif isinstance(msg, AIMessage):
                formatted.append(f"Assistant: {msg.content}")
        return "\n".join(formatted)
    
    def chat(self, question: str) -> Dict[str, Any]:
        """Send a question and get a response."""
        if self.llm is None or self.retriever is None:
            return {"error": "Chatbot not initialized. Call initialize() first."}
        
        try:
            # Retrieve relevant documents
            docs = self.retriever.invoke(question)
            context = self._format_docs(docs)
            
            # Create prompt
            prompt = ChatPromptTemplate.from_messages([
                ("system", """You are a helpful AI assistant that answers questions based on the provided context from documents.

Use the following context to answer the question. If you cannot find the answer in the context, say "I don't have enough information in the provided documents to answer this question."

Context from documents:
{context}

Previous conversation:
{chat_history}

Instructions:
- Provide a clear and helpful answer based on the context
- If citing specific information, mention which document it came from when possible
- Be conversational and friendly
- If the question is a follow-up, consider the chat history"""),
                ("human", "{question}")
            ])
            
            # Create and run chain
            chain = prompt | self.llm | StrOutputParser()
            
            answer = chain.invoke({
                "context": context,
                "chat_history": self._format_chat_history(),
                "question": question
            })
            
            # Update chat history
            self.chat_history.append(HumanMessage(content=question))
            self.chat_history.append(AIMessage(content=answer))
            
            return {
                "answer": answer,
                "source_documents": docs
            }
            
        except Exception as e:
            return {"error": str(e)}
    
    def reset_memory(self):
        """Reset the conversation memory."""
        self.chat_history = []
        print("Conversation memory cleared.")
    
    def get_sources_info(self, source_documents: List[Document]) -> str:
        """Format source documents for display."""
        if not source_documents:
            return "No sources found."
        
        sources_info = []
        for i, doc in enumerate(source_documents, 1):
            source = Path(doc.metadata.get("source", "Unknown")).name
            preview = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
            sources_info.append(f"\n📄 Source {i}: {source}\n   {preview}")
        
        return "\n".join(sources_info)


# ============================================================================
# Sample Documents
# ============================================================================

def create_sample_documents():
    """Create sample documents for testing."""
    documents_dir = Path("./documents")
    documents_dir.mkdir(parents=True, exist_ok=True)
    
    sample1 = """Company Remote Work Policy

Effective Date: January 1, 2024

1. Eligibility
All full-time employees who have completed their probationary period (90 days) are eligible 
for remote work arrangements. Part-time employees may request remote work on a case-by-case basis.

2. Work Hours
Remote employees must maintain their regular work schedule and be available during core hours 
(9:00 AM - 3:00 PM local time). Flexibility is allowed outside core hours with manager approval.

3. Equipment
The company will provide:
- Laptop computer
- One external monitor
- Keyboard and mouse
- Headset for video calls

Employees are responsible for:
- Reliable internet connection (minimum 25 Mbps)
- Appropriate workspace at home

4. Communication
- Daily check-ins with team via Slack
- Weekly video team meetings
- Monthly one-on-ones with managers

5. Security
- Use company VPN for all work activities
- Keep work devices password protected
- Report any security incidents immediately

Contact HR at hr@company.com for questions about this policy.
"""
    
    sample2 = """Product Catalog - TechCorp Solutions

Product: CloudSync Pro
Version: 3.5
Release Date: November 2024

Description:
CloudSync Pro is our flagship cloud synchronization solution designed for enterprise customers.
It provides real-time file synchronization across unlimited devices with military-grade encryption.

Key Features:
- Real-time sync across Windows, Mac, Linux, iOS, and Android
- AES-256 encryption for data at rest and in transit
- Automatic versioning with 90-day history
- Selective sync for bandwidth optimization
- Team folders with granular permissions
- Integration with Microsoft 365, Google Workspace, and Slack

Pricing Tiers:
1. Starter: $10/user/month (up to 10 users, 100GB storage)
2. Business: $20/user/month (up to 100 users, 1TB storage)
3. Enterprise: Custom pricing (unlimited users, unlimited storage)

Technical Requirements:
- Windows 10 or later / macOS 11 or later / Ubuntu 20.04 or later
- Minimum 4GB RAM
- 500MB free disk space for application
- Internet connection (minimum 10 Mbps recommended)

Support:
- Email support: support@techcorp.com
- Phone support: 1-800-TECHCORP (Business and Enterprise only)
"""
    
    sample3 = """Employee Benefits Guide 2024

Health Insurance:
- Medical: 80% company paid, 20% employee contribution
- Dental: 100% company paid for employee, 50% for dependents
- Vision: 100% company paid
- Coverage begins on the first day of employment

Retirement Benefits:
- 401(k) plan with company match up to 6%
- Vesting schedule: 25% per year, fully vested after 4 years

Paid Time Off:
- 15 days PTO for years 1-3
- 20 days PTO for years 4-7
- 25 days PTO for years 8+
- 10 paid holidays per year
- 5 sick days (separate from PTO)

Parental Leave:
- 12 weeks paid maternity leave
- 6 weeks paid paternity leave

Professional Development:
- $2,000 annual learning budget
- Conference attendance (up to 2 per year)

Contact: benefits@company.com
"""
    
    (documents_dir / "company_policy.txt").write_text(sample1, encoding="utf-8")
    (documents_dir / "product_catalog.txt").write_text(sample2, encoding="utf-8")
    (documents_dir / "employee_benefits.txt").write_text(sample3, encoding="utf-8")
    
    print("✅ Sample documents created in ./documents folder")


# ============================================================================
# Main Application
# ============================================================================

def main():
    """Main function to run the chatbot."""
    
    print("=" * 60)
    print("🤖 RAG Chatbot - Document Q&A System")
    print("=" * 60)
    
    # Check for API key
    if not os.environ.get("OPENAI_API_KEY"):
        print("\n⚠️  OPENAI_API_KEY environment variable not set!")
        api_key = input("\nEnter your OpenAI API key: ").strip()
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
        else:
            print("API key required. Exiting.")
            return
    
    # Check if documents exist
    docs_dir = Path("./documents")
    if not docs_dir.exists() or not any(docs_dir.iterdir()):
        print("\n📁 No documents found. Creating sample documents...")
        create_sample_documents()
    
    # Initialize chatbot
    print("\n🔧 Initializing chatbot...")
    chatbot = RAGChatbot()
    
    if not chatbot.initialize():
        return
    
    # Interactive chat loop
    print("\n" + "=" * 60)
    print("💬 Chat Started! Commands: 'quit', 'reset', 'sources'")
    print("=" * 60)
    
    last_response = None
    
    while True:
        try:
            question = input("\n👤 You: ").strip()
            
            if not question:
                continue
            
            if question.lower() == 'quit':
                print("\n👋 Goodbye!")
                break
            
            if question.lower() == 'reset':
                chatbot.reset_memory()
                continue
            
            if question.lower() == 'sources' and last_response:
                print(chatbot.get_sources_info(last_response.get("source_documents", [])))
                continue
            
            # Get response
            print("\n🤔 Thinking...")
            response = chatbot.chat(question)
            last_response = response
            
            if "error" in response:
                print(f"\n❌ Error: {response['error']}")
            else:
                print(f"\n🤖 Assistant: {response['answer']}")
                print("\n   (Type 'sources' to see the documents used)")
        
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")


if __name__ == "__main__":
    main()
