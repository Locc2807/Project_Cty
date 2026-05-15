"""
Main RAG application: Query -> Retrieve -> Generate.
Simple CLI interface for testing the RAG system.
"""

import logging
import sys
from typing import Optional

from core.config import settings
from core.vector_db import VectorDBManager
from rag.retriever import Retriever
from rag.generator import Generator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RAGApplication:
    """
    Main RAG application for question answering.
    Provides CLI interface for querying the knowledge base.
    """
    
    def __init__(self) -> None:
        """
        Initialize RAG application with all components.
        """
        logger.info("Initializing RAG Application...")
        
        # Initialize components
        self.vector_db = VectorDBManager()
        self.retriever = Retriever(vector_db=self.vector_db)
        self.generator = Generator(retriever=self.retriever)
        
        # Check if database has documents
        doc_count = self.vector_db.get_collection_count()
        if doc_count == 0:
            logger.warning("Vector database is empty! Please run ingest_pipeline.py first.")
        else:
            logger.info(f"Vector database loaded with {doc_count} documents")
        
        logger.info("RAG Application ready!")
    
    def query(
        self,
        question: str,
        show_sources: bool = True,
        show_context: bool = False
    ) -> None:
        """
        Process a query and display the answer.
        
        Args:
            question: User question
            show_sources: Whether to display source information
            show_context: Whether to display retrieved context
        """
        try:
            logger.info(f"Processing query: {question}")
            
            # Generate answer with sources
            result = self.generator.generate_with_sources(question)
            
            # Display results
            print("\n" + "=" * 80)
            print("QUESTION:")
            print("=" * 80)
            print(question)
            print("\n" + "=" * 80)
            print("ANSWER:")
            print("=" * 80)
            print(result["answer"])
            
            # Display sources
            if show_sources and result.get("sources"):
                print("\n" + "=" * 80)
                print("SOURCES:")
                print("=" * 80)
                for i, source in enumerate(result["sources"], 1):
                    print(f"{i}. {source['source']} (similarity: {source['similarity_score']:.3f})")
            
            # Display context (if requested)
            if show_context and result.get("context"):
                print("\n" + "=" * 80)
                print("RETRIEVED CONTEXT:")
                print("=" * 80)
                for i, doc in enumerate(result["context"], 1):
                    print(f"\n[Document {i}]")
                    print(doc["document"][:500] + "..." if len(doc["document"]) > 500 else doc["document"])
            
            print("\n")
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            print(f"\nError: {str(e)}\n")
    
    def interactive_mode(self) -> None:
        """
        Run application in interactive CLI mode.
        """
        print("\n" + "=" * 80)
        print("RAG SYSTEM - INTERACTIVE MODE")
        print("=" * 80)
        print(f"Database: {settings.chroma_persist_directory}")
        print(f"Documents: {self.vector_db.get_collection_count()}")
        print(f"Model: {settings.llm_model}")
        print(f"Top-K Results: {settings.top_k_results}")
        print("\nCommands:")
        print("  - Type your question and press Enter")
        print("  - Type 'quit' or 'exit' to exit")
        print("  - Type 'stats' to see database statistics")
        print("=" * 80 + "\n")
        
        while True:
            try:
                # Get user input
                question = input("Your question: ").strip()
                
                if not question:
                    continue
                
                # Handle commands
                if question.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                
                if question.lower() == 'stats':
                    self._show_stats()
                    continue
                
                # Process query
                self.query(question, show_sources=True, show_context=False)
                
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                logger.error(f"Error in interactive mode: {e}")
                print(f"Error: {str(e)}\n")
    
    def _show_stats(self) -> None:
        """
        Display database statistics.
        """
        print("\n" + "=" * 80)
        print("DATABASE STATISTICS")
        print("=" * 80)
        print(f"Collection Name: {settings.chroma_collection_name}")
        print(f"Persist Directory: {settings.chroma_persist_directory}")
        print(f"Total Documents: {self.vector_db.get_collection_count()}")
        print(f"Distance Metric: {settings.distance_metric}")
        print(f"Embedding Model: {settings.embedding_model}")
        print("=" * 80 + "\n")


def main():
    """
    Main entry point for RAG application.
    """
    try:
        app = RAGApplication()
        
        # Check if query provided as command line argument
        if len(sys.argv) > 1:
            question = " ".join(sys.argv[1:])
            app.query(question, show_sources=True, show_context=False)
        else:
            # Run in interactive mode
            app.interactive_mode()
            
    except KeyboardInterrupt:
        print("\n\nGoodbye!")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Application failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
