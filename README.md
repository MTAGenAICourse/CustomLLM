# RAG Chatbot for Custom Documents

A complete RAG (Retrieval-Augmented Generation) solution using LangChain to create a chatbot that answers questions based on your personal or organizational documents.

**Compatible with Python 3.14+ and LangChain 1.x**

> **Fine-tuning:** the labs for fine-tuning images and text (LoRA on a laptop CPU, run with OpenVINO) are in
> [FineTuning/](FineTuning/README.md), with the PAGA-5 slide deck.

## 🚀 Features

- **Multi-format Document Support**: Load PDF, TXT, DOCX files
- **Intelligent Chunking**: Smart document splitting for optimal retrieval
- **Vector Storage**: Persistent embeddings using FAISS
- **Conversational Memory**: Maintains context across multiple questions
- **Source Attribution**: Shows which documents were used to answer
- **Multiple LLM Support**: OpenAI, Azure OpenAI, Google Gemini, or local Ollama
- **Web Interfaces**: Both Gradio and Streamlit options
- **Educational Mode**: Step-by-step logging for teaching RAG concepts
- **Evaluation Tools**: Test and measure your RAG system quality

## 📁 Project Structure

```
CustomLLM/
├── rag_chatbot.py           # Main chatbot with CLI interface
├── rag_chatbot_advanced.py  # Multi-provider version (OpenAI, Gemini, Azure, Ollama)
├── rag_educational.py       # Educational demo with detailed logging
├── rag_web_interface.py     # Gradio web interface
├── rag_streamlit.py         # Streamlit web interface
├── rag_evaluation.py        # Testing and evaluation module
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variable template
├── .env                     # Your API keys (create from .env.example)
├── test_cases.json          # Sample test cases for evaluation
├── TEACHING_GUIDE.md        # Guide for instructors
├── documents/               # Place your documents here
│   ├── *.txt
│   ├── *.pdf
│   └── *.docx
├── vectorstore_faiss/       # Auto-generated FAISS vector database
└── venv/                    # Virtual environment
```

## 🛠️ Setup Instructions

### 1. Create Virtual Environment

```powershell
# Create virtual environment
python -m venv venv

# Activate it
.\venv\Scripts\Activate
```

### 2. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 3. Configure API Key

Create a `.env` file from the example:
```powershell
Copy-Item .env.example .env
```

Edit `.env` and add your API key:
```env
OPENAI_API_KEY="sk-your-api-key-here"
```

**⚠️ Important:** Use `=` not `==` in the .env file!

Optional settings in `.env`:

| Variable | Default | Use it for |
|----------|---------|------------|
| `OPENAI_CHAT_MODEL` | `gpt-3.5-turbo` | The chat model, or the name of your chat deployment |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` (`text-embedding-ada-002` in `rag_streamlit.py` and `rag_chatbot_advanced.py`) | The embedding model, or the name of your embedding deployment |
| `OPENAI_BASE_URL` | OpenAI | Another OpenAI-compatible endpoint |

**Microsoft Foundry / Azure OpenAI:** set `OPENAI_API_KEY` to the key of your resource, `OPENAI_BASE_URL=https://<your-resource>.openai.azure.com/openai/v1/`, and the two model variables to the names of your deployments. A model name that is not deployed gives `404 - The API deployment for this resource does not exist`.

**After changing the embedding model, delete the saved index folders** (`vectorstore/`, `vectorstore_faiss/`, `vectorstore_streamlit/`): vectors from two embedding models cannot be compared.

### 4. Add Your Documents

Place your documents in the `documents/` folder:
- Text files (`.txt`)
- PDF files (`.pdf`)
- Word documents (`.docx`)

### 5. Run the Chatbot

```powershell
# Always use the venv Python:
.\venv\Scripts\python.exe rag_chatbot.py
```

## 📦 Available Scripts

| Script | Purpose | How to Run |
|--------|---------|------------|
| `rag_chatbot.py` | Main CLI chatbot | `.\venv\Scripts\python.exe rag_chatbot.py` |
| `rag_chatbot_advanced.py` | Multi-provider demo | `.\venv\Scripts\python.exe rag_chatbot_advanced.py` |
| `rag_educational.py` | Teaching demo with logging | `.\venv\Scripts\python.exe rag_educational.py` |
| `rag_web_interface.py` | Gradio web UI | `.\venv\Scripts\python.exe rag_web_interface.py` |
| `rag_streamlit.py` | Streamlit web UI | `.\venv\Scripts\streamlit.exe run rag_streamlit.py` |
| `rag_evaluation.py` | Run test cases | `.\venv\Scripts\python.exe rag_evaluation.py` |

## 💡 Usage Examples

### Basic CLI Usage

```python
from rag_chatbot import RAGChatbot

chatbot = RAGChatbot()
if chatbot.initialize():
    response = chatbot.chat("What is our remote work policy?")
    print(response["answer"])
```

### Using Different LLM Providers

```python
from rag_chatbot_advanced import RAGChatbotAdvanced, LLMProvider

# OpenAI (default)
chatbot = RAGChatbotAdvanced(llm_provider=LLMProvider.OPENAI)

# Google Gemini
chatbot = RAGChatbotAdvanced(
    llm_provider=LLMProvider.GEMINI,
    model_name="gemini-1.5-flash"
)

# Azure OpenAI
chatbot = RAGChatbotAdvanced(llm_provider=LLMProvider.AZURE_OPENAI)

# Local Ollama (free, private)
chatbot = RAGChatbotAdvanced(
    llm_provider=LLMProvider.OLLAMA,
    model_name="llama2"
)
```

### Running the Streamlit Web Interface

```powershell
.\venv\Scripts\streamlit.exe run rag_streamlit.py
# Opens at http://localhost:8501
```

### Evaluating Your RAG System

```python
from rag_evaluation import RAGEvaluator
from rag_chatbot import RAGChatbot

# Create chatbot and evaluator
chatbot = RAGChatbot()
chatbot.initialize()

evaluator = RAGEvaluator(chatbot)
evaluator.load_test_cases("test_cases.json")
evaluator.run_all_tests()
evaluator.print_report()
```

## 📚 How RAG Works

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Documents  │ ──▶ │   Chunks    │ ──▶ │  Embeddings │
└─────────────┘     └─────────────┘     └──────┬──────┘
                                               │
                                               ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Answer    │ ◀── │     LLM     │ ◀── │  Retrieved  │
│             │     │  (GPT/etc)  │     │   Chunks    │
└─────────────┘     └─────────────┘     └─────────────┘
        ▲                                      ▲
        │                                      │
        └──────────── Question ────────────────┘
```

**Pipeline Steps:**
1. **Document Loading**: Parse PDF, TXT, DOCX files
2. **Chunking**: Split into ~1000 character pieces with overlap
3. **Embedding**: Convert text to vectors using OpenAI embeddings
4. **Storage**: Save vectors in FAISS for fast retrieval
5. **Retrieval**: Find top-k most similar chunks to the question
6. **Generation**: LLM generates answer grounded in retrieved context

## ⚙️ Configuration Options

| Option | Default | Description |
|--------|---------|-------------|
| `DOCUMENTS_DIR` | `./documents` | Path to your documents |
| `VECTORSTORE_PATH` | `./vectorstore_faiss` | Where to store embeddings |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `RETRIEVAL_K` | `4` | Number of chunks to retrieve |
| `MODEL_NAME` | `gpt-3.5-turbo`, or `OPENAI_CHAT_MODEL` from `.env` | LLM model to use |
| `TEMPERATURE` | `0.7` | Response creativity (0-1) |

## 🎓 For Educators

This project includes teaching materials for BSc Gen AI courses:

- **`rag_educational.py`** - Interactive demo with step-by-step explanations
- **`TEACHING_GUIDE.md`** - Lesson plans and discussion questions
- **`test_cases.json`** - Sample evaluation test cases

The educational demo pauses at each step and explains:
- What embeddings are and why they matter
- How vector similarity search works
- The role of chunking in retrieval quality

## 🔧 Troubleshooting

### ModuleNotFoundError
Always use the venv Python:
```powershell
.\venv\Scripts\python.exe your_script.py
```

### "API key not found"
- Check `.env` file exists and uses `=` not `==`
- Ensure `python-dotenv` is loading (check imports)

### "404 - The API deployment for this resource does not exist"
- The model name is not available on your endpoint: set `OPENAI_CHAT_MODEL` and `OPENAI_EMBEDDING_MODEL` in `.env`

### The Gradio chat shows "Error"
- Gradio 6 changed the chat history format; `rag_web_interface.py` now supports both. Update the file.

### "Rate limit exceeded"
- Add credits to your OpenAI account
- Or use Ollama for free local inference

### Pydantic V1 Warning
This is expected on Python 3.14 - the code still works correctly.

## 🔒 Security Notes

- Never commit your `.env` file (it's in `.gitignore`)
- Keep sensitive documents secure
- The `documents/` folder is excluded from git

## 📄 License

This project is for educational purposes. Use responsibly with your organization's data policies.
