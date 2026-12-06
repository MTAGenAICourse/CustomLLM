"""
RAG Educational Demo with Logging
=================================
This version includes detailed logging to help students understand
what's happening at each step of the RAG pipeline.

Perfect for classroom demonstrations and learning.
"""

import os
import logging
from pathlib import Path
from typing import List
from datetime import datetime

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

# Set OPENAI_CHAT_MODEL / OPENAI_EMBEDDING_MODEL in .env to use other models or deployments
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-3.5-turbo")
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser


# ============================================================================
# Educational Logging Setup
# ============================================================================

class ColoredFormatter(logging.Formatter):
    """Custom formatter with colors for different log levels."""
    
    COLORS = {
        'DEBUG': '\033[94m',     # Blue
        'INFO': '\033[92m',      # Green
        'WARNING': '\033[93m',   # Yellow
        'ERROR': '\033[91m',     # Red
        'STEP': '\033[95m',      # Magenta
        'RESET': '\033[0m'       # Reset
    }
    
    def format(self, record):
        color = self.COLORS.get(record.levelname, self.COLORS['RESET'])
        reset = self.COLORS['RESET']
        record.msg = f"{color}{record.msg}{reset}"
        return super().format(record)


def setup_logging(verbose: bool = True):
    """Setup logging for educational purposes."""
    logger = logging.getLogger('RAG_EDU')
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    
    # Clear existing handlers
    logger.handlers = []
    
    # Console handler with colors
    console = logging.StreamHandler()
    console.setFormatter(ColoredFormatter('%(message)s'))
    logger.addHandler(console)
    
    return logger


# ============================================================================
# Educational RAG Pipeline
# ============================================================================

class RAGEducational:
    """
    Educational RAG implementation with detailed step-by-step logging.
    
    This class is designed for teaching purposes, showing students
    exactly what happens at each stage of the RAG pipeline.
    """
    
    def __init__(self, documents_dir: str = "./documents", verbose: bool = True):
        self.documents_dir = Path(documents_dir)
        self.logger = setup_logging(verbose)
        self.vectorstore = None
        self.chain = None
        self.memory = None
        
        # Statistics for learning
        self.stats = {
            "documents_loaded": 0,
            "chunks_created": 0,
            "embeddings_created": 0,
            "queries_processed": 0,
            "chunks_retrieved": 0
        }
    
    def print_banner(self, text: str, char: str = "="):
        """Print a banner for visual separation."""
        line = char * 60
        self.logger.info(f"\n{line}")
        self.logger.info(f"  {text}")
        self.logger.info(f"{line}\n")
    
    def print_step(self, step_num: int, title: str, description: str):
        """Print a numbered step with description."""
        self.logger.info(f"\n📍 STEP {step_num}: {title}")
        self.logger.info(f"   {description}")
        self.logger.info("-" * 50)
    
    # -------------------------------------------------------------------------
    # STEP 1: Document Loading
    # -------------------------------------------------------------------------
    
    def load_documents(self) -> List[Document]:
        """
        STEP 1: Load documents from files.
        
        This is the first step in RAG - getting your data into the system.
        We support multiple file formats (TXT, PDF, etc.)
        """
        self.print_step(
            1, 
            "DOCUMENT LOADING",
            "Reading files from disk and converting to text"
        )
        
        documents = []
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        
        # Find all supported files
        txt_files = list(self.documents_dir.glob("**/*.txt"))
        pdf_files = list(self.documents_dir.glob("**/*.pdf"))
        
        self.logger.info(f"   📂 Scanning: {self.documents_dir}")
        self.logger.info(f"   📄 Found {len(txt_files)} TXT files")
        self.logger.info(f"   📄 Found {len(pdf_files)} PDF files")
        
        # Load text files
        for file_path in txt_files:
            try:
                loader = TextLoader(str(file_path), encoding="utf-8")
                docs = loader.load()
                documents.extend(docs)
                
                # Show what we loaded
                content_preview = docs[0].page_content[:100].replace('\n', ' ')
                self.logger.info(f"\n   ✓ Loaded: {file_path.name}")
                self.logger.info(f"     Preview: \"{content_preview}...\"")
                self.logger.info(f"     Characters: {len(docs[0].page_content)}")
                
            except Exception as e:
                self.logger.error(f"   ✗ Error loading {file_path.name}: {e}")
        
        # Load PDF files
        for file_path in pdf_files:
            try:
                loader = PyPDFLoader(str(file_path))
                docs = loader.load()
                documents.extend(docs)
                self.logger.info(f"   ✓ Loaded: {file_path.name} ({len(docs)} pages)")
            except Exception as e:
                self.logger.error(f"   ✗ Error loading {file_path.name}: {e}")
        
        self.stats["documents_loaded"] = len(documents)
        self.logger.info(f"\n   📊 Total documents loaded: {len(documents)}")
        
        return documents
    
    # -------------------------------------------------------------------------
    # STEP 2: Text Chunking
    # -------------------------------------------------------------------------
    
    def chunk_documents(
        self, 
        documents: List[Document],
        chunk_size: int = 500,
        chunk_overlap: int = 100
    ) -> List[Document]:
        """
        STEP 2: Split documents into smaller chunks.
        
        Why chunk?
        - LLMs have token limits
        - Smaller chunks = more precise retrieval
        - Overlap ensures we don't lose context at boundaries
        """
        self.print_step(
            2,
            "TEXT CHUNKING",
            f"Splitting documents into chunks (size={chunk_size}, overlap={chunk_overlap})"
        )
        
        self.logger.info(f"\n   🔧 Chunk Settings:")
        self.logger.info(f"      • Chunk Size: {chunk_size} characters")
        self.logger.info(f"      • Overlap: {chunk_overlap} characters")
        self.logger.info(f"      • Why overlap? To preserve context at chunk boundaries")
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        chunks = splitter.split_documents(documents)
        
        # Show chunking results
        self.logger.info(f"\n   📊 Chunking Results:")
        self.logger.info(f"      • Input: {len(documents)} documents")
        self.logger.info(f"      • Output: {len(chunks)} chunks")
        
        # Show sample chunks
        if chunks:
            self.logger.info(f"\n   📝 Sample Chunks (first 3):")
            for i, chunk in enumerate(chunks[:3]):
                preview = chunk.page_content[:80].replace('\n', ' ')
                source = Path(chunk.metadata.get('source', 'unknown')).name
                self.logger.info(f"\n      Chunk {i+1}:")
                self.logger.info(f"      Source: {source}")
                self.logger.info(f"      Length: {len(chunk.page_content)} chars")
                self.logger.info(f"      Preview: \"{preview}...\"")
        
        self.stats["chunks_created"] = len(chunks)
        
        return chunks
    
    # -------------------------------------------------------------------------
    # STEP 3: Create Embeddings
    # -------------------------------------------------------------------------
    
    def create_embeddings(self, chunks: List[Document]) -> FAISS:
        """
        STEP 3: Convert text chunks into vector embeddings.
        
        What are embeddings?
        - Dense numerical representations of text
        - Capture semantic meaning (similar texts = similar vectors)
        - Enable mathematical similarity search
        """
        self.print_step(
            3,
            "EMBEDDING CREATION",
            "Converting text to vectors using OpenAI embeddings"
        )
        
        self.logger.info(f"\n   🧠 What are Embeddings?")
        self.logger.info(f"      • Each chunk becomes a vector (list of numbers)")
        self.logger.info(f"      • Vectors capture the MEANING of the text")
        self.logger.info(f"      • Similar meanings = vectors point in similar directions")
        
        self.logger.info(f"\n   ⏳ Creating embeddings for {len(chunks)} chunks...")
        self.logger.info(f"      (This calls the OpenAI Embeddings API)")
        
        embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
        
        # Show what an embedding looks like
        if chunks:
            sample_text = chunks[0].page_content[:100]
            sample_embedding = embeddings.embed_query(sample_text)
            
            self.logger.info(f"\n   🔢 Sample Embedding:")
            self.logger.info(f"      Text: \"{sample_text[:50]}...\"")
            self.logger.info(f"      Vector dimensions: {len(sample_embedding)}")
            self.logger.info(f"      First 5 values: {sample_embedding[:5]}")
        
        # Create vector store
        self.logger.info(f"\n   💾 Storing vectors in FAISS...")
        vectorstore = FAISS.from_documents(
            documents=chunks,
            embedding=embeddings
        )
        
        self.stats["embeddings_created"] = len(chunks)
        self.logger.info(f"   ✓ Created and stored {len(chunks)} embeddings")
        
        return vectorstore
    
    # -------------------------------------------------------------------------
    # STEP 4: Retrieval
    # -------------------------------------------------------------------------
    
    def demonstrate_retrieval(self, query: str, k: int = 3):
        """
        STEP 4: Demonstrate how retrieval works.
        
        When you ask a question:
        1. Your question is converted to an embedding
        2. We find the k most similar chunks
        3. These chunks become context for the LLM
        """
        self.print_step(
            4,
            "RETRIEVAL DEMONSTRATION",
            f"Finding the {k} most relevant chunks for your query"
        )
        
        self.logger.info(f"\n   ❓ Query: \"{query}\"")
        
        # Convert query to embedding (same model as the index)
        embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
        query_embedding = embeddings.embed_query(query)
        
        self.logger.info(f"\n   🔢 Query Embedding:")
        self.logger.info(f"      Dimensions: {len(query_embedding)}")
        self.logger.info(f"      First 5 values: {query_embedding[:5]}")
        
        # Retrieve similar documents
        self.logger.info(f"\n   🔍 Searching for similar chunks...")
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        
        self.logger.info(f"\n   📋 Retrieved {len(results)} chunks:")
        for i, (doc, score) in enumerate(results):
            source = Path(doc.metadata.get('source', 'unknown')).name
            preview = doc.page_content[:100].replace('\n', ' ')
            
            self.logger.info(f"\n      Result {i+1}:")
            self.logger.info(f"      Similarity Score: {score:.4f} (lower = more similar)")
            self.logger.info(f"      Source: {source}")
            self.logger.info(f"      Content: \"{preview}...\"")
        
        self.stats["chunks_retrieved"] += len(results)
        
        return results
    
    # -------------------------------------------------------------------------
    # STEP 5: Generation
    # -------------------------------------------------------------------------
    
    def setup_chain(self):
        """
        STEP 5: Setup the generation chain.
        
        The chain combines:
        - Retriever: finds relevant chunks
        - LLM: generates answers using the chunks as context
        - Memory: remembers conversation history
        """
        self.print_step(
            5,
            "CHAIN SETUP",
            "Connecting retriever, LLM, and memory"
        )
        
        self.logger.info(f"\n   🔗 Chain Components:")
        self.logger.info(f"      1. Retriever → finds relevant document chunks")
        self.logger.info(f"      2. LLM (GPT) → generates natural language answers")
        self.logger.info(f"      3. Memory → maintains conversation context")
        
        self.llm = ChatOpenAI(model=CHAT_MODEL, temperature=0.7)
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})
        self.chat_history = []
        
        self.logger.info(f"\n   ✓ Chain ready!")
        self.logger.info(f"   ✓ Model: {CHAT_MODEL}")
        self.logger.info(f"   ✓ Retrieval k: 3")
    
    # -------------------------------------------------------------------------
    # Full Pipeline
    # -------------------------------------------------------------------------
    
    def initialize(self, chunk_size: int = 500, chunk_overlap: int = 100):
        """Run the full initialization pipeline."""
        self.print_banner("RAG PIPELINE INITIALIZATION")
        
        # Step 1: Load
        documents = self.load_documents()
        if not documents:
            self.logger.error("No documents found! Add files to ./documents folder")
            return False
        
        input("\n   Press Enter to continue to Step 2 (Chunking)...")
        
        # Step 2: Chunk
        chunks = self.chunk_documents(documents, chunk_size, chunk_overlap)
        
        input("\n   Press Enter to continue to Step 3 (Embeddings)...")
        
        # Step 3: Embed
        self.vectorstore = self.create_embeddings(chunks)
        
        input("\n   Press Enter to continue to Step 4 (Chain Setup)...")
        
        # Step 5: Setup chain
        self.setup_chain()
        
        self.print_banner("INITIALIZATION COMPLETE")
        self.print_stats()
        
        return True
    
    def ask(self, question: str, show_sources: bool = True) -> str:
        """Ask a question with detailed logging."""
        self.print_banner(f"PROCESSING QUESTION")
        
        self.logger.info(f"   ❓ Question: \"{question}\"")
        
        # Show retrieval
        self.logger.info(f"\n   🔍 Step 1: Retrieving relevant chunks...")
        
        # Retrieve documents
        docs = self.retriever.invoke(question)
        context = "\n\n".join(
            f"[Source: {doc.metadata.get('source', 'Unknown')}]\n{doc.page_content}"
            for doc in docs
        )
        
        # Format chat history
        history_text = "No previous conversation."
        if self.chat_history:
            history_text = "\n".join(
                f"Human: {m.content}" if isinstance(m, HumanMessage) else f"Assistant: {m.content}"
                for m in self.chat_history[-6:]
            )
        
        # Get response
        self.logger.info(f"   🤖 Step 2: Generating answer with LLM...")
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful AI assistant. Answer based on the context provided.

Context:
{context}

Previous conversation:
{chat_history}"""),
            ("human", "{question}")
        ])
        
        chain = prompt | self.llm | StrOutputParser()
        answer = chain.invoke({
            "context": context,
            "chat_history": history_text,
            "question": question
        })
        
        # Update history
        self.chat_history.append(HumanMessage(content=question))
        self.chat_history.append(AIMessage(content=answer))
        
        self.logger.info(f"\n   💬 Answer:")
        self.logger.info(f"   {answer}")
        
        if show_sources and docs:
            self.logger.info(f"\n   📚 Sources Used:")
            for i, doc in enumerate(docs):
                source = Path(doc.metadata.get('source', 'unknown')).name
                self.logger.info(f"      {i+1}. {source}")
        
        self.stats["queries_processed"] += 1
        
        return answer
    
    def print_stats(self):
        """Print statistics about the RAG system."""
        self.logger.info(f"\n   📊 Pipeline Statistics:")
        self.logger.info(f"      • Documents loaded: {self.stats['documents_loaded']}")
        self.logger.info(f"      • Chunks created: {self.stats['chunks_created']}")
        self.logger.info(f"      • Embeddings stored: {self.stats['embeddings_created']}")
        self.logger.info(f"      • Queries processed: {self.stats['queries_processed']}")
    
    def experiment_chunk_sizes(self, sizes: List[int] = [200, 500, 1000]):
        """
        Educational experiment: Compare different chunk sizes.
        """
        self.print_banner("EXPERIMENT: CHUNK SIZE COMPARISON")
        
        documents = self.load_documents()
        
        self.logger.info(f"\n   🔬 Comparing chunk sizes: {sizes}")
        
        for size in sizes:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=size,
                chunk_overlap=size // 5
            )
            chunks = splitter.split_documents(documents)
            
            avg_len = sum(len(c.page_content) for c in chunks) / len(chunks)
            
            self.logger.info(f"\n   Chunk Size: {size}")
            self.logger.info(f"      → Number of chunks: {len(chunks)}")
            self.logger.info(f"      → Average chunk length: {avg_len:.0f} chars")
        
        self.logger.info(f"\n   💡 Observation:")
        self.logger.info(f"      Smaller chunks = More chunks, more precise retrieval")
        self.logger.info(f"      Larger chunks = Fewer chunks, more context per chunk")


# ============================================================================
# Interactive Demo
# ============================================================================

def run_demo():
    """Run an interactive educational demo."""
    
    print("\n" + "=" * 60)
    print("   🎓 RAG EDUCATIONAL DEMO")
    print("   Learn how Retrieval-Augmented Generation works")
    print("=" * 60)
    
    # Check API key
    if not os.environ.get("OPENAI_API_KEY"):
        api_key = input("\nEnter your OpenAI API key: ").strip()
        os.environ["OPENAI_API_KEY"] = api_key
    
    # Create sample documents if needed
    docs_dir = Path("./documents")
    if not docs_dir.exists() or not any(docs_dir.glob("*.txt")):
        print("\n📁 Creating sample documents for the demo...")
        create_sample_docs()
    
    # Initialize RAG
    rag = RAGEducational(verbose=True)
    
    print("\n" + "-" * 60)
    print("We'll now walk through each step of the RAG pipeline.")
    print("Press Enter after each step to continue.")
    print("-" * 60)
    
    input("\nPress Enter to start the pipeline...")
    
    if rag.initialize(chunk_size=500, chunk_overlap=100):
        print("\n" + "=" * 60)
        print("   💬 INTERACTIVE Q&A SESSION")
        print("   Type 'quit' to exit, 'stats' for statistics")
        print("=" * 60)
        
        while True:
            question = input("\n👤 Your question: ").strip()
            
            if question.lower() == 'quit':
                break
            elif question.lower() == 'stats':
                rag.print_stats()
            elif question.lower() == 'retrieval':
                query = input("   Enter query to see retrieval: ")
                rag.demonstrate_retrieval(query)
            elif question:
                rag.ask(question)


def create_sample_docs():
    """Create sample documents for the demo."""
    docs_dir = Path("./documents")
    docs_dir.mkdir(exist_ok=True)
    
    # Sample 1: Company info
    (docs_dir / "company_info.txt").write_text("""
TechStart Inc. - Company Overview

Founded: 2020
Headquarters: San Francisco, California
Employees: 150

Mission Statement:
We believe technology should empower everyone. Our mission is to create 
intuitive software solutions that help small businesses thrive in the digital age.

Products:
1. CloudManager Pro - Cloud infrastructure management
2. DataSync - Real-time data synchronization
3. SecureVault - Enterprise security solution

Company Values:
- Innovation: We constantly push boundaries
- Transparency: Open communication at all levels  
- Customer Focus: Our customers' success is our success
- Sustainability: Committed to environmental responsibility

Contact: info@techstart.com
""", encoding="utf-8")
    
    # Sample 2: HR Policy
    (docs_dir / "hr_policy.txt").write_text("""
TechStart Inc. - Employee Handbook (2024)

WORKING HOURS
Standard hours are 9 AM to 5 PM, Monday through Friday.
Flexible scheduling is available with manager approval.
Core hours (mandatory): 10 AM to 3 PM.

REMOTE WORK POLICY
Employees may work remotely up to 3 days per week.
Full remote arrangements require VP approval.
All remote workers must have reliable internet (25+ Mbps).

PAID TIME OFF
- Years 1-2: 15 days PTO
- Years 3-5: 20 days PTO
- Years 6+: 25 days PTO
- 10 paid holidays annually
- 5 sick days (separate from PTO)

BENEFITS
- Health insurance: 80% company paid
- Dental and vision: 100% company paid
- 401(k) with 4% company match
- $1,500 annual learning budget
- Monthly wellness stipend: $50

PARENTAL LEAVE
- Primary caregiver: 16 weeks paid
- Secondary caregiver: 6 weeks paid
""", encoding="utf-8")
    
    # Sample 3: Product docs
    (docs_dir / "product_docs.txt").write_text("""
CloudManager Pro - User Guide

OVERVIEW
CloudManager Pro is a comprehensive cloud infrastructure management platform.
It supports AWS, Azure, Google Cloud, and private cloud deployments.

KEY FEATURES

1. Unified Dashboard
   - View all cloud resources in one place
   - Real-time metrics and monitoring
   - Cost tracking and optimization suggestions

2. Automated Scaling
   - Set scaling rules based on metrics
   - Schedule scaling for predictable workloads
   - AI-powered scaling recommendations

3. Security Management
   - Compliance monitoring (SOC2, HIPAA, GDPR)
   - Vulnerability scanning
   - Access control and audit logs

4. Cost Optimization
   - Identify unused resources
   - Reserved instance recommendations
   - Budget alerts and forecasting

PRICING
- Starter: $99/month (up to 50 resources)
- Professional: $299/month (up to 200 resources)  
- Enterprise: Custom pricing (unlimited)

SUPPORT
- Email: support@techstart.com
- Phone: 1-800-TECHSTART (Professional and Enterprise)
- Documentation: docs.techstart.com
""", encoding="utf-8")
    
    print("✓ Created 3 sample documents in ./documents/")


if __name__ == "__main__":
    run_demo()
