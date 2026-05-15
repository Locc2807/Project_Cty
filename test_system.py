"""
Comprehensive test script for RAG system components.
Run this to verify all components are working correctly.
"""

import sys
import logging
from pathlib import Path
from typing import List, Tuple

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RAGSystemTester:
    """
    Test suite for RAG system components.
    """
    
    def __init__(self):
        self.passed_tests: List[str] = []
        self.failed_tests: List[Tuple[str, str]] = []
    
    def run_all_tests(self) -> bool:
        """
        Run all tests and return overall success status.
        
        Returns:
            True if all tests passed, False otherwise
        """
        print("\n" + "=" * 80)
        print("RAG SYSTEM - COMPREHENSIVE TEST SUITE")
        print("=" * 80 + "\n")
        
        # Test 1: Environment Configuration
        self.test_environment_config()
        
        # Test 2: Document Loading
        self.test_document_loading()
        
        # Test 3: Text Cleaning
        self.test_text_cleaning()
        
        # Test 4: Chunking
        self.test_chunking()
        
        # Test 5: Embeddings
        self.test_embeddings()
        
        # Test 6: Vector Database
        self.test_vector_database()
        
        # Test 7: Retrieval (if DB has data)
        self.test_retrieval()
        
        # Test 8: Generation (if DB has data)
        self.test_generation()
        
        # Print summary
        self.print_summary()
        
        return len(self.failed_tests) == 0
    
    def test_environment_config(self):
        """Test environment configuration loading."""
        test_name = "Environment Configuration"
        print(f"Testing: {test_name}...")
        
        try:
            from core.config import settings
            
            # Check critical settings
            assert settings.openai_api_key, "OpenAI API key not set"
            assert settings.chroma_persist_directory, "ChromaDB directory not set"
            assert settings.embedding_model, "Embedding model not set"
            assert settings.llm_model, "LLM model not set"
            
            print(f"  ✓ OpenAI API Key: {'*' * 20}{settings.openai_api_key[-4:]}")
            print(f"  ✓ ChromaDB Directory: {settings.chroma_persist_directory}")
            print(f"  ✓ Embedding Model: {settings.embedding_model}")
            print(f"  ✓ LLM Model: {settings.llm_model}")
            print(f"  ✓ Top-K Results: {settings.top_k_results}")
            
            self.passed_tests.append(test_name)
            print(f"✅ {test_name} PASSED\n")
            
        except Exception as e:
            self.failed_tests.append((test_name, str(e)))
            print(f"❌ {test_name} FAILED: {e}\n")
    
    def test_document_loading(self):
        """Test document loading functionality."""
        test_name = "Document Loading"
        print(f"Testing: {test_name}...")
        
        try:
            from ingestion.loaders import DocumentLoaderFactory
            
            # Check if sample document exists
            sample_path = Path("data/sample_document.txt")
            if not sample_path.exists():
                raise FileNotFoundError("Sample document not found in data/")
            
            # Load document
            loader = DocumentLoaderFactory()
            docs = loader.load_document(str(sample_path))
            
            assert len(docs) > 0, "No documents loaded"
            assert docs[0].page_content, "Document has no content"
            assert "source" in docs[0].metadata, "Document missing source metadata"
            
            print(f"  ✓ Loaded {len(docs)} document(s)")
            print(f"  ✓ Content length: {len(docs[0].page_content)} characters")
            print(f"  ✓ Metadata: {docs[0].metadata}")
            print(f"  ✓ Supported formats: {loader.get_supported_extensions()}")
            
            self.passed_tests.append(test_name)
            print(f"✅ {test_name} PASSED\n")
            
        except Exception as e:
            self.failed_tests.append((test_name, str(e)))
            print(f"❌ {test_name} FAILED: {e}\n")
    
    def test_text_cleaning(self):
        """Test text cleaning functionality."""
        test_name = "Text Cleaning"
        print(f"Testing: {test_name}...")
        
        try:
            from ingestion.cleaner import DataCleaner
            
            cleaner = DataCleaner()
            
            # Test various cleaning operations
            dirty_text = "This   has    extra   spaces\n\n\nand\n\n\nmultiple newlines"
            clean_text = cleaner.clean_text(dirty_text)
            
            assert clean_text, "Cleaned text is empty"
            assert "  " not in clean_text, "Extra spaces not removed"
            
            print(f"  ✓ Original: {repr(dirty_text[:50])}")
            print(f"  ✓ Cleaned: {repr(clean_text[:50])}")
            print(f"  ✓ Whitespace normalization: Working")
            
            self.passed_tests.append(test_name)
            print(f"✅ {test_name} PASSED\n")
            
        except Exception as e:
            self.failed_tests.append((test_name, str(e)))
            print(f"❌ {test_name} FAILED: {e}\n")
    
    def test_chunking(self):
        """Test document chunking functionality."""
        test_name = "Document Chunking"
        print(f"Testing: {test_name}...")
        
        try:
            from ingestion.chunker import FallbackChunker
            from langchain.schema import Document
            
            # Use fallback chunker for testing (doesn't require API calls)
            chunker = FallbackChunker()
            
            test_doc = Document(
                page_content="This is a test document. " * 100,
                metadata={"source": "test.txt"}
            )
            
            chunks = chunker.chunk_documents([test_doc])
            
            assert len(chunks) > 0, "No chunks created"
            assert all(chunk.page_content for chunk in chunks), "Empty chunks found"
            
            print(f"  ✓ Created {len(chunks)} chunks")
            print(f"  ✓ First chunk length: {len(chunks[0].page_content)} characters")
            print(f"  ✓ Metadata preserved: {chunks[0].metadata}")
            
            self.passed_tests.append(test_name)
            print(f"✅ {test_name} PASSED\n")
            
        except Exception as e:
            self.failed_tests.append((test_name, str(e)))
            print(f"❌ {test_name} FAILED: {e}\n")
    
    def test_embeddings(self):
        """Test embedding generation."""
        test_name = "Embedding Generation"
        print(f"Testing: {test_name}...")
        
        try:
            from rag.embeddings import EmbeddingManager
            
            embedder = EmbeddingManager()
            
            # Test query embedding
            test_text = "Machine learning is a subset of artificial intelligence"
            embedding = embedder.embed_query(test_text)
            
            assert embedding, "Embedding is empty"
            assert len(embedding) > 0, "Embedding has no dimensions"
            assert isinstance(embedding[0], float), "Embedding values not floats"
            
            print(f"  ✓ Generated embedding")
            print(f"  ✓ Dimension: {len(embedding)}")
            print(f"  ✓ First 5 values: {[f'{v:.4f}' for v in embedding[:5]]}")
            print(f"  ✓ Model: {embedder.model_name}")
            
            self.passed_tests.append(test_name)
            print(f"✅ {test_name} PASSED\n")
            
        except Exception as e:
            self.failed_tests.append((test_name, str(e)))
            print(f"❌ {test_name} FAILED: {e}\n")
    
    def test_vector_database(self):
        """Test vector database operations."""
        test_name = "Vector Database"
        print(f"Testing: {test_name}...")
        
        try:
            from core.vector_db import VectorDBManager
            
            db = VectorDBManager()
            
            # Check database initialization
            assert db.client, "ChromaDB client not initialized"
            assert db.collection, "Collection not created"
            
            count = db.get_collection_count()
            
            print(f"  ✓ Database initialized")
            print(f"  ✓ Collection: {db.collection_name}")
            print(f"  ✓ Persist directory: {db.persist_directory}")
            print(f"  ✓ Document count: {count}")
            print(f"  ✓ Distance metric: cosine")
            
            self.passed_tests.append(test_name)
            print(f"✅ {test_name} PASSED\n")
            
        except Exception as e:
            self.failed_tests.append((test_name, str(e)))
            print(f"❌ {test_name} FAILED: {e}\n")
    
    def test_retrieval(self):
        """Test document retrieval."""
        test_name = "Document Retrieval"
        print(f"Testing: {test_name}...")
        
        try:
            from core.vector_db import VectorDBManager
            from rag.retriever import Retriever
            
            db = VectorDBManager()
            
            # Check if database has documents
            if db.get_collection_count() == 0:
                print(f"  ⚠️  Skipping: Database is empty (run ingest_pipeline.py first)")
                print(f"⏭️  {test_name} SKIPPED\n")
                return
            
            retriever = Retriever()
            
            # Test retrieval
            test_query = "What is machine learning?"
            results = retriever.retrieve(test_query, n_results=3)
            
            assert results, "No results returned"
            assert len(results) > 0, "Empty results list"
            assert "document" in results[0], "Result missing document field"
            assert "similarity_score" in results[0], "Result missing similarity score"
            
            print(f"  ✓ Retrieved {len(results)} documents")
            print(f"  ✓ Top result similarity: {results[0]['similarity_score']:.3f}")
            print(f"  ✓ Preview: {results[0]['document'][:100]}...")
            
            self.passed_tests.append(test_name)
            print(f"✅ {test_name} PASSED\n")
            
        except Exception as e:
            self.failed_tests.append((test_name, str(e)))
            print(f"❌ {test_name} FAILED: {e}\n")
    
    def test_generation(self):
        """Test answer generation."""
        test_name = "Answer Generation"
        print(f"Testing: {test_name}...")
        
        try:
            from core.vector_db import VectorDBManager
            from rag.generator import Generator
            
            db = VectorDBManager()
            
            # Check if database has documents
            if db.get_collection_count() == 0:
                print(f"  ⚠️  Skipping: Database is empty (run ingest_pipeline.py first)")
                print(f"⏭️  {test_name} SKIPPED\n")
                return
            
            generator = Generator()
            
            # Test generation
            test_question = "What is supervised learning?"
            result = generator.generate_with_sources(test_question)
            
            assert result, "No result returned"
            assert "answer" in result, "Result missing answer field"
            assert result["answer"], "Answer is empty"
            assert "sources" in result, "Result missing sources field"
            
            print(f"  ✓ Generated answer")
            print(f"  ✓ Answer length: {len(result['answer'])} characters")
            print(f"  ✓ Sources used: {len(result['sources'])}")
            print(f"  ✓ Answer preview: {result['answer'][:150]}...")
            
            self.passed_tests.append(test_name)
            print(f"✅ {test_name} PASSED\n")
            
        except Exception as e:
            self.failed_tests.append((test_name, str(e)))
            print(f"❌ {test_name} FAILED: {e}\n")
    
    def print_summary(self):
        """Print test summary."""
        print("\n" + "=" * 80)
        print("TEST SUMMARY")
        print("=" * 80)
        
        total_tests = len(self.passed_tests) + len(self.failed_tests)
        
        print(f"\nTotal Tests: {total_tests}")
        print(f"✅ Passed: {len(self.passed_tests)}")
        print(f"❌ Failed: {len(self.failed_tests)}")
        
        if self.passed_tests:
            print("\n✅ Passed Tests:")
            for test in self.passed_tests:
                print(f"  • {test}")
        
        if self.failed_tests:
            print("\n❌ Failed Tests:")
            for test, error in self.failed_tests:
                print(f"  • {test}: {error}")
        
        print("\n" + "=" * 80)
        
        if len(self.failed_tests) == 0:
            print("🎉 ALL TESTS PASSED! Your RAG system is ready to use.")
        else:
            print("⚠️  Some tests failed. Please check the errors above.")
        
        print("=" * 80 + "\n")


def main():
    """Main entry point for test script."""
    tester = RAGSystemTester()
    success = tester.run_all_tests()
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
