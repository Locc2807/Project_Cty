"""
Main ingestion pipeline: Load -> Clean -> Chunk -> Embed -> Insert to DB.
Processes documents from data directory and stores in ChromaDB.
"""

import logging
from pathlib import Path
from typing import List, Optional
import sys

from langchain_core.documents import Document

from core.config import settings
from core.vector_db import VectorDBManager
from ingestion.loaders import DocumentLoaderFactory
from ingestion.cleaner import DataCleaner
from ingestion.chunker import SemanticChunker, FallbackChunker
from rag.embeddings import EmbeddingManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class IngestionPipeline:
    """
    Complete ingestion pipeline for RAG system.
    Orchestrates document loading, cleaning, chunking, embedding, and storage.
    """
    
    def __init__(
        self,
        data_directory: Optional[str] = None,
        use_semantic_chunking: bool = True,
        batch_size: int = 100
    ) -> None:
        """
        Initialize ingestion pipeline with all components.
        
        Args:
            data_directory: Path to directory containing documents
            use_semantic_chunking: Whether to use semantic chunking (vs fixed-size)
            batch_size: Number of chunks to process per batch
        """
        self.data_directory = data_directory or settings.data_directory
        self.batch_size = batch_size
        
        # Initialize components
        self.loader = DocumentLoaderFactory()
        self.cleaner = DataCleaner(
            remove_extra_whitespace=True,
            normalize_unicode=True,
            remove_urls=False,
            mask_pii=False
        )
        
        # Initialize chunker
        if use_semantic_chunking:
            try:
                self.chunker = SemanticChunker()
                logger.info("Using semantic chunking")
            except Exception as e:
                logger.warning(f"Semantic chunking failed, using fallback: {e}")
                self.chunker = FallbackChunker()
        else:
            self.chunker = FallbackChunker()
            logger.info("Using fallback chunking")
        
        self.embedding_manager = EmbeddingManager(batch_size=batch_size)
        self.vector_db = VectorDBManager()
        
        logger.info(f"Ingestion pipeline initialized for: {self.data_directory}")
    
    def run(self) -> None:
        """
        Execute the complete ingestion pipeline.
        """
        try:
            # Step 1: Load documents
            logger.info("=" * 60)
            logger.info("STEP 1: Loading documents")
            logger.info("=" * 60)
            documents = self._load_documents()
            
            if not documents:
                logger.error("No documents loaded. Exiting.")
                return
            
            # Step 2: Clean documents
            logger.info("=" * 60)
            logger.info("STEP 2: Cleaning documents")
            logger.info("=" * 60)
            cleaned_documents = self._clean_documents(documents)
            
            # Step 3: Chunk documents
            logger.info("=" * 60)
            logger.info("STEP 3: Chunking documents")
            logger.info("=" * 60)
            chunks = self._chunk_documents(cleaned_documents)
            
            # Step 4: Generate embeddings and insert to DB
            logger.info("=" * 60)
            logger.info("STEP 4: Generating embeddings and inserting to DB")
            logger.info("=" * 60)
            self._embed_and_insert(chunks)
            
            # Summary
            logger.info("=" * 60)
            logger.info("INGESTION COMPLETE")
            logger.info("=" * 60)
            logger.info(f"Total documents in DB: {self.vector_db.get_collection_count()}")
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            raise
    
    def _load_documents(self) -> List[Document]:
        """
        Load all documents from data directory.
        
        Returns:
            List of loaded Document objects
        """
        data_path = Path(self.data_directory)
        
        if not data_path.exists():
            logger.error(f"Data directory not found: {self.data_directory}")
            logger.info("Creating data directory...")
            data_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Please add documents to: {self.data_directory}")
            return []
        
        try:
            documents = self.loader.load_directory(str(data_path))
            logger.info(f"Loaded {len(documents)} documents")
            return documents
        except Exception as e:
            logger.error(f"Error loading documents: {e}")
            raise
    
    def _clean_documents(self, documents: List[Document]) -> List[Document]:
        """
        Clean document text content.
        
        Args:
            documents: List of documents to clean
        
        Returns:
            List of cleaned documents
        """
        try:
            cleaned = self.cleaner.clean_documents(documents)
            logger.info(f"Cleaned {len(cleaned)} documents")
            return cleaned
        except Exception as e:
            logger.error(f"Error cleaning documents: {e}")
            raise
    
    def _chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Chunk documents into smaller segments.
        
        Args:
            documents: List of documents to chunk
        
        Returns:
            List of document chunks
        """
        try:
            chunks = self.chunker.chunk_documents(documents)
            logger.info(f"Created {len(chunks)} chunks")
            return chunks
        except Exception as e:
            logger.error(f"Error chunking documents: {e}")
            raise
    
    def _embed_and_insert(self, chunks: List[Document]) -> None:
        """
        Generate embeddings and insert chunks into vector database in batches.
        
        Args:
            chunks: List of document chunks to embed and insert
        """
        total_chunks = len(chunks)
        
        for i in range(0, total_chunks, self.batch_size):
            batch = chunks[i:i + self.batch_size]
            batch_num = i // self.batch_size + 1
            total_batches = (total_chunks + self.batch_size - 1) // self.batch_size
            
            logger.info(f"Processing batch {batch_num}/{total_batches} ({len(batch)} chunks)")
            
            try:
                # Extract texts and metadata
                texts = [chunk.page_content for chunk in batch]
                metadatas = [chunk.metadata for chunk in batch]
                
                # Generate IDs
                ids = [
                    metadata.get("chunk_id", f"chunk_{i + idx}")
                    for idx, metadata in enumerate(metadatas)
                ]
                
                # Generate embeddings
                embeddings = self.embedding_manager.embed_documents(texts)
                
                # Insert to database
                self.vector_db.add_documents(
                    documents=texts,
                    embeddings=embeddings,
                    metadatas=metadatas,
                    ids=ids
                )
                
                logger.info(f"Batch {batch_num} inserted successfully")
                
            except Exception as e:
                logger.error(f"Error processing batch {batch_num}: {e}")
                raise


def main():
    """
    Main entry point for ingestion pipeline.
    """
    logger.info("Starting RAG Ingestion Pipeline")
    logger.info(f"Data directory: {settings.data_directory}")
    logger.info(f"ChromaDB directory: {settings.chroma_persist_directory}")
    
    try:
        pipeline = IngestionPipeline()
        pipeline.run()
        logger.info("Pipeline completed successfully!")
        
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Pipeline failed with error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
