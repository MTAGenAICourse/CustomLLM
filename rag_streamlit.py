"""
RAG Chatbot with Streamlit Web Interface
=========================================
A modern, interactive web interface for the RAG chatbot using Streamlit.
Features: Chat history, source citations, document upload, and real-time responses.
"""

import os
import tempfile
from pathlib import Path
from typing import List

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

import streamlit as st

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
    DOCUMENTS_DIR = "./documents"
    VECTORSTORE_PATH = "./vectorstore_streamlit"
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    # Set OPENAI_CHAT_MODEL / OPENAI_EMBEDDING_MODEL in .env to use other models or deployments
    MODEL_NAME = os.getenv("OPENAI_CHAT_MODEL", "gpt-3.5-turbo")
    EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-ada-002")
    RETRIEVAL_K = 4


# ============================================================================
# RAG Chatbot Class
# ============================================================================

class RAGChatbot:
    """Streamlit-optimized RAG Chatbot."""
    
    def __init__(self):
        self.embeddings = None
        self.vectorstore = None
        self.llm = None
        self.retriever = None
        
    def initialize(self) -> bool:
        """Initialize the chatbot components."""
        try:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                st.error("⚠️ OPENAI_API_KEY not found in environment variables!")
                return False
            
            self.embeddings = OpenAIEmbeddings(model=Config.EMBEDDING_MODEL)
            self.llm = ChatOpenAI(
                model_name=Config.MODEL_NAME,
                temperature=0.7
            )
            
            # Try to load existing vectorstore
            if os.path.exists(Config.VECTORSTORE_PATH):
                self.vectorstore = FAISS.load_local(
                    Config.VECTORSTORE_PATH,
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                self.retriever = self.vectorstore.as_retriever(
                    search_kwargs={"k": Config.RETRIEVAL_K}
                )
                return True
            
            # Build from documents if no vectorstore exists
            return self.build_from_documents()
            
        except Exception as e:
            st.error(f"Initialization error: {e}")
            return False
    
    def build_from_documents(self) -> bool:
        """Build vectorstore from documents directory."""
        documents = self.load_documents(Config.DOCUMENTS_DIR)
        
        if not documents:
            st.warning("📁 No documents found. Upload some documents to get started!")
            return False
        
        chunks = self.split_documents(documents)
        self.create_vectorstore(chunks)
        return True
    
    def load_documents(self, directory: str) -> List[Document]:
        """Load documents from a directory."""
        documents = []
        doc_dir = Path(directory)
        doc_dir.mkdir(parents=True, exist_ok=True)
        
        # Load text files
        for file_path in doc_dir.glob("**/*.txt"):
            try:
                loader = TextLoader(str(file_path), encoding="utf-8")
                documents.extend(loader.load())
            except Exception as e:
                st.warning(f"Error loading {file_path.name}: {e}")
        
        # Load PDF files
        for file_path in doc_dir.glob("**/*.pdf"):
            try:
                loader = PyPDFLoader(str(file_path))
                documents.extend(loader.load())
            except Exception as e:
                st.warning(f"Error loading {file_path.name}: {e}")
        
        return documents
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        return splitter.split_documents(documents)
    
    def create_vectorstore(self, chunks: List[Document]):
        """Create and save vectorstore."""
        with st.spinner("Creating embeddings... This may take a moment."):
            self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
            self.vectorstore.save_local(Config.VECTORSTORE_PATH)
            self.retriever = self.vectorstore.as_retriever(
                search_kwargs={"k": Config.RETRIEVAL_K}
            )
    
    def add_uploaded_files(self, uploaded_files) -> int:
        """Process and add uploaded files to the vectorstore."""
        all_documents = []
        
        for uploaded_file in uploaded_files:
            # Save to temp file
            with tempfile.NamedTemporaryFile(delete=False, suffix=uploaded_file.name) as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name
            
            try:
                if uploaded_file.name.endswith('.txt'):
                    loader = TextLoader(tmp_path, encoding="utf-8")
                elif uploaded_file.name.endswith('.pdf'):
                    loader = PyPDFLoader(tmp_path)
                else:
                    st.warning(f"Unsupported file type: {uploaded_file.name}")
                    continue
                
                documents = loader.load()
                # Add source metadata
                for doc in documents:
                    doc.metadata["source"] = uploaded_file.name
                all_documents.extend(documents)
                
            except Exception as e:
                st.error(f"Error processing {uploaded_file.name}: {e}")
            finally:
                os.unlink(tmp_path)
        
        if all_documents:
            chunks = self.split_documents(all_documents)
            
            if self.vectorstore is None:
                self.create_vectorstore(chunks)
            else:
                with st.spinner("Adding documents to knowledge base..."):
                    self.vectorstore.add_documents(chunks)
                    self.vectorstore.save_local(Config.VECTORSTORE_PATH)
            
            return len(chunks)
        
        return 0
    
    def ask(self, question: str, chat_history: List) -> tuple:
        """Ask a question and get an answer with sources."""
        if not self.retriever or not self.llm:
            return "Chatbot not initialized. Please check your API key.", []
        
        # Retrieve relevant documents
        docs = self.retriever.invoke(question)
        context = "\n\n".join([doc.page_content for doc in docs])
        
        # Format chat history
        history_text = ""
        for human, ai in chat_history[-5:]:  # Last 5 exchanges
            history_text += f"Human: {human}\nAssistant: {ai}\n"
        
        # Create prompt
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful assistant that answers questions based on the provided context.
            Use the context to answer the question accurately. If you cannot find the answer in the context, 
            say so honestly.
            
            Context:
            {context}
            
            Previous conversation:
            {history}"""),
            ("human", "{question}")
        ])
        
        # Generate answer
        chain = prompt | self.llm | StrOutputParser()
        answer = chain.invoke({
            "context": context,
            "history": history_text,
            "question": question
        })
        
        # Extract sources
        sources = list(set([
            doc.metadata.get("source", "Unknown") 
            for doc in docs
        ]))
        
        return answer, sources


# ============================================================================
# Streamlit UI
# ============================================================================

def main():
    # Page configuration
    st.set_page_config(
        page_title="RAG Chatbot",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS
    st.markdown("""
        <style>
        .stApp {
            max-width: 1200px;
            margin: 0 auto;
        }
        .chat-message {
            padding: 1rem;
            border-radius: 0.5rem;
            margin-bottom: 1rem;
        }
        .user-message {
            background-color: #e3f2fd;
        }
        .assistant-message {
            background-color: #f5f5f5;
        }
        .source-tag {
            display: inline-block;
            background-color: #e0e0e0;
            padding: 0.2rem 0.5rem;
            border-radius: 0.25rem;
            margin: 0.1rem;
            font-size: 0.8rem;
        }
        </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.title("🤖 RAG Chatbot")
    st.markdown("*Ask questions about your documents using AI*")
    
    # Initialize session state
    if "chatbot" not in st.session_state:
        st.session_state.chatbot = RAGChatbot()
        st.session_state.initialized = False
    
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Initialize button
        if st.button("🔄 Initialize / Refresh", use_container_width=True):
            with st.spinner("Initializing chatbot..."):
                st.session_state.initialized = st.session_state.chatbot.initialize()
                if st.session_state.initialized:
                    st.success("✅ Chatbot ready!")
                else:
                    st.error("❌ Initialization failed")
        
        st.divider()
        
        # Document upload
        st.header("📄 Upload Documents")
        uploaded_files = st.file_uploader(
            "Add documents to the knowledge base",
            type=["txt", "pdf"],
            accept_multiple_files=True,
            help="Upload .txt or .pdf files"
        )
        
        if uploaded_files and st.button("📤 Process Uploads", use_container_width=True):
            if not st.session_state.initialized:
                st.session_state.initialized = st.session_state.chatbot.initialize()
            
            chunks_added = st.session_state.chatbot.add_uploaded_files(uploaded_files)
            if chunks_added > 0:
                st.success(f"✅ Added {chunks_added} chunks from {len(uploaded_files)} file(s)")
            else:
                st.warning("No chunks were added")
        
        st.divider()
        
        # Clear chat
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.messages = []
            st.rerun()
        
        st.divider()
        
        # Info
        st.header("ℹ️ About")
        st.markdown("""
        This chatbot uses **RAG** (Retrieval-Augmented Generation) to answer 
        questions based on your documents.
        
        **How it works:**
        1. Documents are split into chunks
        2. Chunks are converted to embeddings
        3. Your question finds relevant chunks
        4. GPT generates an answer from context
        
        **Supported files:** `.txt`, `.pdf`
        """)
    
    # Auto-initialize on first run
    if not st.session_state.initialized:
        with st.spinner("🔧 Initializing chatbot..."):
            st.session_state.initialized = st.session_state.chatbot.initialize()
    
    # Main chat interface
    if st.session_state.initialized:
        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if "sources" in message and message["sources"]:
                    st.caption("📚 Sources: " + ", ".join(message["sources"]))
        
        # Chat input
        if prompt := st.chat_input("Ask a question about your documents..."):
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    answer, sources = st.session_state.chatbot.ask(
                        prompt, 
                        st.session_state.chat_history
                    )
                
                st.markdown(answer)
                if sources:
                    st.caption("📚 Sources: " + ", ".join(sources))
                
                # Update history
                st.session_state.chat_history.append((prompt, answer))
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })
    else:
        st.info("👆 Click 'Initialize / Refresh' in the sidebar to start, or upload some documents.")
        
        # Show sample documents info
        doc_dir = Path(Config.DOCUMENTS_DIR)
        if doc_dir.exists():
            files = list(doc_dir.glob("**/*.txt")) + list(doc_dir.glob("**/*.pdf"))
            if files:
                st.markdown("**📁 Documents found:**")
                for f in files[:10]:
                    st.markdown(f"- {f.name}")
                if len(files) > 10:
                    st.markdown(f"- *...and {len(files) - 10} more*")


if __name__ == "__main__":
    main()
