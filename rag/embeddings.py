"""
Embedding model management for document and query vectorization.
Handles batch processing and embedding generation.
"""

from typing import List, Optional
import logging

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

from core.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmbeddingManager:
    """
    Manages embedding generation for documents and queries.
    Supports batch processing for efficient embedding creation.
    """
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        batch_size: int = 100
    ) -> None:
        """
        Initialize embedding manager with OpenAI embeddings.
        
        Args:
            model_name: OpenAI embedding model name. Defaults to config value.
            batch_size: Number of texts to embed in each batch
        """
        self.model_name = model_name or settings.embedding_model
        self.batch_size = batch_size
        
        # Initialize OpenAI embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2"
        )
        
        logger.info(f"Embedding manager initialized with model: {self.model_name}")
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of documents.
        
        Args:
            texts: List of text strings to embed
        
        Returns:
            List of embedding vectors
        """
        try:
            embeddings = self.embeddings.embed_documents(texts)
            logger.info(f"Generated embeddings for {len(texts)} documents")
            return embeddings
        except Exception as e:
            logger.error(f"Error generating document embeddings: {e}")
            raise
    
    def embed_query(self, text: str) -> List[float]:
        """
        Generate embedding for a single query.
        
        Args:
            text: Query text to embed
        
        Returns:
            Embedding vector
        """
        try:
            embedding = self.embeddings.embed_query(text)
            logger.info("Generated query embedding")
            return embedding
        except Exception as e:
            logger.error(f"Error generating query embedding: {e}")
            raise
    
    def embed_documents_batch(
        self,
        documents: List[Document]
    ) -> List[List[float]]:
        """
        Generate embeddings for documents in batches for efficiency.
        
        Args:
            documents: List of Document objects to embed
        
        Returns:
            List of embedding vectors
        """
        all_embeddings: List[List[float]] = []
        texts = [doc.page_content for doc in documents]
        
        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            try:
                batch_embeddings = self.embed_documents(batch)
                all_embeddings.extend(batch_embeddings)
                logger.info(
                    f"Processed batch {i // self.batch_size + 1} "
                    f"({len(batch)} documents)"
                )
            except Exception as e:
                logger.error(f"Error processing batch {i // self.batch_size + 1}: {e}")
                raise
        
        return all_embeddings
    
    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of the embedding vectors.
        
        Returns:
            Embedding dimension
        """
        return settings.embedding_dimension
