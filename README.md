# RAG System Backend - Production-Ready Implementation

A modular, production-ready Retrieval-Augmented Generation (RAG) system built with Python, following SOLID principles and best practices.

## 🏗️ Architecture

This RAG system implements a clean, modular architecture with strict separation of concerns:

- **Core**: Configuration management and vector database setup
- **Ingestion**: Document loading, cleaning, and semantic chunking
- **RAG**: Embeddings, retrieval, and answer generation

## 📁 Project Structure

```
project_root/
├── core/
│   ├── __init__.py
│   ├── config.py          # Pydantic BaseSettings for environment variables
│   └── vector_db.py       # ChromaDB persistent client with cosine distance
├── ingestion/
│   ├── __init__.py
│   ├── loaders.py         # Factory Pattern for PDF, DOCX, TXT, JSON
│   ├── cleaner.py         # Text cleaning and normalization
│   └── chunker.py         # Semantic chunking implementation
├── rag/
│   ├── __init__.py
│   ├── embeddings.py      # OpenAI embedding model setup
│   ├── retriever.py       # ChromaDB query with similarity search
│   └── generator.py       # LLM-based answer generation
├── ingest_pipeline.py     # Main ingestion script
├── app.py                 # Main RAG application (CLI)
├── requirements.txt
├── .env.example
└── README.md
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or create the project directory
cd project_root

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

```bash
# Copy example environment file
cp .env.example .env

# Edit .env and add your OpenAI API key
# OPENAI_API_KEY=your_api_key_here
```

### 3. Prepare Data

```bash
# Create data directory
mkdir data

# Add your documents (PDF, DOCX, TXT, JSON) to the data/ folder
```

### 4. Run Ingestion Pipeline

```bash
# Process documents and build vector database
python ingest_pipeline.py
```

This will:
- Load all documents from `data/` directory
- Clean and normalize text
- Create semantic chunks
- Generate embeddings
- Store in ChromaDB with cosine distance metric

### 5. Query the System

```bash
# Interactive mode
python app.py

# Single query mode
python app.py "What is the main topic of the documents?"
```

## 🔧 Configuration Options

All configuration is managed through environment variables (`.env` file):

### OpenAI Settings
- `OPENAI_API_KEY`: Your OpenAI API key (required)
- `EMBEDDING_MODEL`: Embedding model (default: `text-embedding-3-small`)
- `LLM_MODEL`: Language model (default: `gpt-4-turbo-preview`)
- `LLM_TEMPERATURE`: Generation temperature (default: `0.7`)
- `LLM_MAX_TOKENS`: Max response tokens (default: `1000`)

### ChromaDB Settings
- `CHROMA_PERSIST_DIRECTORY`: Database storage path (default: `./chroma_db`)
- `CHROMA_COLLECTION_NAME`: Collection name (default: `rag_documents`)
- `DISTANCE_METRIC`: Similarity metric (default: `cosine`)

### Retrieval Settings
- `TOP_K_RESULTS`: Number of documents to retrieve (default: `5`)

### Chunking Settings
- `CHUNK_SIZE`: Target chunk size (default: `1000`)
- `CHUNK_OVERLAP`: Overlap between chunks (default: `200`)

### Data Settings
- `DATA_DIRECTORY`: Source documents directory (default: `./data`)

## 📚 Key Features

### 1. **Modular Architecture**
- Single Responsibility Principle (SOLID)
- Factory Pattern for document loaders
- Dependency injection throughout
- Comprehensive type hints

### 2. **Semantic Chunking**
- Uses embeddings to detect semantic boundaries
- Maintains context integrity
- Includes metadata (source, page, chunk ID)
- Fallback to character-based chunking

### 3. **Robust Data Cleaning**
- Unicode normalization
- Whitespace cleanup
- Optional PII masking
- URL removal
- Special character handling

### 4. **Persistent Vector Storage**
- ChromaDB with disk persistence
- Cosine distance metric
- Batch processing for efficiency
- Automatic collection management

### 5. **Production-Ready Error Handling**
- Comprehensive logging
- Try-except blocks throughout
- Graceful degradation
- Informative error messages

## 🔍 Usage Examples

### Interactive Mode

```bash
python app.py
```

```
Your question: What are the key features of the product?
```

### Programmatic Usage

```python
from rag.retriever import Retriever
from rag.generator import Generator

# Initialize components
retriever = Retriever()
generator = Generator(retriever=retriever)

# Generate answer
result = generator.generate_with_sources(
    question="What is machine learning?",
    n_results=5
)

print(result["answer"])
print(result["sources"])
```

### Custom Configuration

```python
from core.vector_db import VectorDBManager
from rag.embeddings import EmbeddingManager
from rag.retriever import Retriever

# Custom setup
vector_db = VectorDBManager(
    persist_directory="./custom_db",
    collection_name="my_collection"
)

embedding_manager = EmbeddingManager(
    model_name="text-embedding-3-large",
    batch_size=50
)

retriever = Retriever(
    vector_db=vector_db,
    embedding_manager=embedding_manager,
    top_k=10
)
```

## 🧪 Testing the System

### 1. Test Document Loading

```python
from ingestion.loaders import DocumentLoaderFactory

loader = DocumentLoaderFactory()
docs = loader.load_document("data/sample.pdf")
print(f"Loaded {len(docs)} documents")
```

### 2. Test Cleaning

```python
from ingestion.cleaner import DataCleaner

cleaner = DataCleaner()
cleaned_text = cleaner.clean_text("Your   text   here")
print(cleaned_text)
```

### 3. Test Retrieval

```python
from rag.retriever import Retriever

retriever = Retriever()
results = retriever.retrieve("machine learning", n_results=3)
for result in results:
    print(f"Score: {result['similarity_score']:.3f}")
    print(f"Text: {result['document'][:200]}...")
```

## 📊 Database Management

### View Statistics

```python
from core.vector_db import VectorDBManager

db = VectorDBManager()
print(f"Total documents: {db.get_collection_count()}")
```

### Reset Database (Caution!)

```python
from core.vector_db import VectorDBManager

db = VectorDBManager()
db.reset_database()  # Deletes all data!
```

## 🛠️ Extending the System

### Add New Document Loaders

Edit `ingestion/loaders.py`:

```python
from langchain_community.document_loaders import CSVLoader

class DocumentLoaderFactory:
    LOADER_MAPPING = {
        ".pdf": PyPDFLoader,
        ".csv": CSVLoader,  # Add new loader
        # ...
    }
```

### Custom Cleaning Rules

Edit `ingestion/cleaner.py`:

```python
class DataCleaner:
    def custom_clean(self, text: str) -> str:
        # Your custom cleaning logic
        return text
```

### Custom RAG Prompts

```python
from rag.generator import Generator

custom_prompt = """You are an expert assistant.
Context: {context}
"""

generator = Generator(system_prompt=custom_prompt)
```

## 🐛 Troubleshooting

### Issue: "No documents loaded"
- Check that documents exist in `data/` directory
- Verify file extensions are supported (.pdf, .docx, .txt, .json)
- Check file permissions

### Issue: "OpenAI API error"
- Verify `OPENAI_API_KEY` in `.env` file
- Check API key validity
- Ensure sufficient API credits

### Issue: "ChromaDB error"
- Check write permissions for `CHROMA_PERSIST_DIRECTORY`
- Ensure sufficient disk space
- Try resetting the database

### Issue: "Semantic chunking failed"
- System automatically falls back to character-based chunking
- Check OpenAI API connectivity
- Verify embedding model availability

## 📝 Best Practices

1. **Environment Variables**: Never commit `.env` file to version control
2. **Batch Size**: Adjust based on available memory (default: 100)
3. **Chunk Size**: Tune based on document type (default: 1000)
4. **Top-K**: Balance between context and relevance (default: 5)
5. **Temperature**: Lower for factual, higher for creative (default: 0.7)

## 🔒 Security Considerations

- API keys stored in environment variables only
- Optional PII masking in data cleaner
- No hardcoded credentials
- Secure file handling with proper error checking

## 📄 License

This project is provided as-is for educational and commercial use.

## 🤝 Contributing

Contributions welcome! Please follow:
- Type hints for all functions
- Docstrings for public methods
- SOLID principles
- Comprehensive error handling

## 📧 Support

For issues or questions, please check:
1. This README
2. Code docstrings
3. LangChain documentation
4. ChromaDB documentation
