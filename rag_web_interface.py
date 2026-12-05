"""
RAG Chatbot with Gradio Web Interface
=====================================
A user-friendly web interface for the RAG chatbot.
Great for demos and letting students interact without code.
"""

import os
from pathlib import Path

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

# Set OPENAI_CHAT_MODEL / OPENAI_EMBEDDING_MODEL in .env to use other models or deployments
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-3.5-turbo")
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

# Check for required packages
try:
    import gradio as gr
except ImportError:
    print("Please install gradio: pip install gradio")
    exit(1)

# Gradio 6 keeps the chat history as role/content messages; earlier versions use (question, answer) pairs
GRADIO_MESSAGES = int(gr.__version__.split(".")[0]) >= 6

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser


# ============================================================================
# RAG System (simplified for web interface)
# ============================================================================

class WebRAG:
    """RAG system optimized for web interface."""
    
    def __init__(self):
        self.vectorstore = None
        self.llm = None
        self.retriever = None
        self.chat_history = []
        self.is_initialized = False
        self.documents_dir = Path("./documents")
        self.stats = {"docs": 0, "chunks": 0, "queries": 0}
    
    def initialize(self, chunk_size: int = 500) -> str:
        """Initialize the RAG system."""
        try:
            # Check for API key
            if not os.environ.get("OPENAI_API_KEY"):
                return "❌ Error: OPENAI_API_KEY not set"
            
            # Load documents
            documents = self._load_documents()
            if not documents:
                return "❌ No documents found in ./documents folder"
            
            self.stats["docs"] = len(documents)
            
            # Chunk documents
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_size // 5
            )
            chunks = splitter.split_documents(documents)
            self.stats["chunks"] = len(chunks)
            
            # Create embeddings
            embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
            self.vectorstore = FAISS.from_documents(
                documents=chunks,
                embedding=embeddings
            )
            
            # Setup LLM and retriever
            self.llm = ChatOpenAI(model=CHAT_MODEL, temperature=0.7)
            self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})
            self.chat_history = []
            
            self.is_initialized = True
            return f"✅ Initialized! Loaded {self.stats['docs']} documents, created {self.stats['chunks']} chunks"
            
        except Exception as e:
            return f"❌ Error: {str(e)}"
    
    def _load_documents(self):
        """Load all documents."""
        documents = []
        self.documents_dir.mkdir(exist_ok=True)
        
        for f in self.documents_dir.glob("**/*.txt"):
            try:
                loader = TextLoader(str(f), encoding="utf-8")
                documents.extend(loader.load())
            except:
                pass
        
        for f in self.documents_dir.glob("**/*.pdf"):
            try:
                loader = PyPDFLoader(str(f))
                documents.extend(loader.load())
            except:
                pass
        
        return documents
    
    def ask(self, question: str) -> tuple:
        """Ask a question, return (answer, sources)."""
        if not self.is_initialized:
            return "Please initialize the system first!", ""
        
        if not question.strip():
            return "Please enter a question.", ""
        
        try:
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
            
            # Create prompt and get response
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
            
            self.stats["queries"] += 1
            
            # Format sources
            sources = []
            for doc in docs:
                source = Path(doc.metadata.get("source", "unknown")).name
                preview = doc.page_content[:150].replace("\n", " ")
                sources.append(f"📄 **{source}**\n> {preview}...")
            
            sources_text = "\n\n".join(sources) if sources else "No sources found"
            
            return answer, sources_text
            
        except Exception as e:
            return f"Error: {str(e)}", ""
    
    def reset(self):
        """Reset conversation memory."""
        self.chat_history = []
        return "🔄 Conversation history cleared!"
    
    def get_stats(self) -> str:
        """Get system statistics."""
        return f"""
**System Statistics**
- Documents loaded: {self.stats['docs']}
- Chunks created: {self.stats['chunks']}
- Queries processed: {self.stats['queries']}
- Status: {'✅ Ready' if self.is_initialized else '⏳ Not initialized'}
"""


# ============================================================================
# Gradio Interface
# ============================================================================

def create_interface():
    """Create the Gradio web interface."""
    
    rag = WebRAG()
    
    def init_system(api_key, chunk_size):
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
        return rag.initialize(chunk_size)
    
    def ask_question(question, history):
        answer, sources = rag.ask(question)
        history = history or []
        if GRADIO_MESSAGES:
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": answer})
        else:
            history.append((question, answer))
        return history, sources, ""
    
    def reset_chat():
        return [], rag.reset()
    
    # Build interface
    with gr.Blocks(title="RAG Chatbot Demo", theme=gr.themes.Soft()) as demo:
        
        gr.Markdown("""
        # 🤖 RAG Chatbot - Educational Demo
        
        This demo shows how **Retrieval-Augmented Generation (RAG)** works.
        Ask questions about documents and see how the system retrieves relevant information.
        """)
        
        with gr.Tab("💬 Chat"):
            with gr.Row():
                with gr.Column(scale=2):
                    chatbot = gr.Chatbot(
                        label="Conversation",
                        height=400
                    )
                    
                    with gr.Row():
                        question = gr.Textbox(
                            label="Your Question",
                            placeholder="Ask anything about the documents...",
                            scale=4
                        )
                        submit_btn = gr.Button("Ask", variant="primary")
                    
                    with gr.Row():
                        clear_btn = gr.Button("🔄 Clear Chat")
                        stats_btn = gr.Button("📊 Stats")
                
                with gr.Column(scale=1):
                    sources_box = gr.Markdown(
                        label="Sources",
                        value="*Sources will appear here after you ask a question*"
                    )
            
            # Event handlers
            submit_btn.click(
                ask_question,
                inputs=[question, chatbot],
                outputs=[chatbot, sources_box, question]
            )
            
            question.submit(
                ask_question,
                inputs=[question, chatbot],
                outputs=[chatbot, sources_box, question]
            )
            
            clear_btn.click(
                reset_chat,
                outputs=[chatbot, sources_box]
            )
            
            stats_btn.click(
                lambda: rag.get_stats(),
                outputs=[sources_box]
            )
        
        with gr.Tab("⚙️ Setup"):
            gr.Markdown("""
            ### System Configuration
            
            1. Enter your OpenAI API key (or set `OPENAI_API_KEY` environment variable)
            2. Adjust chunk size if needed
            3. Click Initialize
            
            **Note:** Place your documents in the `./documents` folder before initializing.
            """)
            
            api_key_input = gr.Textbox(
                label="OpenAI API Key",
                type="password",
                placeholder="sk-..."
            )
            
            chunk_slider = gr.Slider(
                minimum=200,
                maximum=2000,
                value=500,
                step=100,
                label="Chunk Size (characters)"
            )
            
            init_btn = gr.Button("🚀 Initialize System", variant="primary")
            init_output = gr.Textbox(label="Status", interactive=False)
            
            init_btn.click(
                init_system,
                inputs=[api_key_input, chunk_slider],
                outputs=[init_output]
            )
        
        with gr.Tab("📚 How It Works"):
            gr.Markdown("""
            ## How RAG Works
            
            **RAG = Retrieval-Augmented Generation**
            
            ### The Problem
            Large Language Models (LLMs) like GPT:
            - Have a knowledge cutoff date
            - Don't know about your private documents
            - Can hallucinate (make up information)
            
            ### The Solution: RAG
            
            ```
            Your Documents → Split into Chunks → Convert to Embeddings → Store in Vector DB
                                                                              ↓
            Question → Find Similar Chunks → Add to Prompt → LLM → Answer with Sources
            ```
            
            ### Key Steps
            
            1. **Document Loading** 📄
               - Read files (PDF, TXT, DOCX)
               - Extract text content
            
            2. **Chunking** ✂️
               - Split documents into smaller pieces
               - Overlap chunks to preserve context
            
            3. **Embedding** 🔢
               - Convert text to numerical vectors
               - Similar meanings → similar vectors
            
            4. **Retrieval** 🔍
               - When you ask a question, find similar chunks
               - Use vector similarity search
            
            5. **Generation** 💬
               - Send question + relevant chunks to LLM
               - LLM generates answer using the context
            
            ### Why This Matters
            
            - ✅ Answers grounded in your documents
            - ✅ No need to retrain the model
            - ✅ Easy to update (just add documents)
            - ✅ Source attribution (know where info came from)
            """)
        
        with gr.Tab("🧪 Experiments"):
            gr.Markdown("""
            ## Try These Experiments
            
            ### Experiment 1: Chunk Size
            Change the chunk size in Setup and compare results:
            - **Small (200)**: More precise but might miss context
            - **Medium (500)**: Good balance
            - **Large (1000)**: More context but less precise
            
            ### Experiment 2: Question Phrasing
            Try asking the same thing different ways:
            - "What is the remote work policy?"
            - "Can I work from home?"
            - "How many days can employees work remotely?"
            
            ### Experiment 3: Out-of-Scope Questions
            Ask about something NOT in the documents.
            What does the system do?
            
            ### Experiment 4: Follow-up Questions
            Ask a follow-up question without repeating context.
            Does the system remember the conversation?
            
            ### Discussion Questions
            1. What happens if two documents contradict each other?
            2. How would you handle documents in different languages?
            3. What are the privacy implications of RAG?
            4. When should you NOT use RAG?
            """)
    
    return demo


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("   🎓 RAG Chatbot - Web Interface")
    print("=" * 50)
    
    # Create sample docs if needed
    docs_dir = Path("./documents")
    if not docs_dir.exists() or not any(docs_dir.glob("*.txt")):
        print("\n📁 Creating sample documents...")
        docs_dir.mkdir(exist_ok=True)
        
        # Quick sample docs
        (docs_dir / "sample.txt").write_text("""
Company Policy Document

Remote Work: Employees may work from home up to 3 days per week.
PTO: 15 days for years 1-2, 20 days for years 3-5, 25 days for 6+ years.
Benefits: Health insurance (80% covered), 401k with 4% match.
Core Hours: 10 AM to 3 PM (mandatory), flexible outside these hours.
        """, encoding="utf-8")
        print("   ✓ Created sample.txt")
    
    print("\n🚀 Starting web interface...")
    print("   Open your browser to the URL shown below\n")
    
    demo = create_interface()
    demo.launch(share=False)
