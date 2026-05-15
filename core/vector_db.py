"""
ChromaDB vector database manager with persistent storage.
Handles database initialization, collection management, and CRUD operations.
"""

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb import Collection
from typing import List, Dict, Any, Optional
import logging

from .config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorDBManager:
    """
    Manages ChromaDB persistent client and collection operations.
    Ensures data is stored on disk with cosine distance metric.
    """
    
    def __init__(
        self,
        persist_directory: Optional[str] = None,
        collection_name: Optional[str] = None
    ) -> None:
        """
        Initialize ChromaDB with persistent storage.
        
        Args:
            persist_directory: Path to store ChromaDB data. Defaults to config value.
            collection_name: Name of the collection. Defaults to config value.
        """
        self.persist_directory = persist_directory or settings.chroma_persist_directory
        self.collection_name = collection_name or settings.chroma_collection_name
        
        # Initialize persistent client
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        logger.info(f"ChromaDB initialized at: {self.persist_directory}")
        
        # Get or create collection with cosine distance
        self.collection: Collection = self._get_or_create_collection()
    
    def _get_or_create_collection(self) -> Collection:
        """
        Get existing collection or create new one with cosine distance metric.
        
        Returns:
            ChromaDB Collection instance
        """
        try:
            collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}  # Explicitly set cosine distance
            )
            logger.info(f"Collection '{self.collection_name}' ready with cosine distance metric")
            return collection
        except Exception as e:
            logger.error(f"Error creating collection: {e}")
            raise
    
    def add_documents(
        self,
        documents: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict[str, Any]],
        ids: List[str]
    ) -> None:
        """
        Add documents with embeddings to the collection.
        
        Args:
            documents: List of document texts
            embeddings: List of embedding vectors
            metadatas: List of metadata dictionaries
            ids: List of unique document IDs
        """
        try:
            self.collection.add(
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids
            )
            logger.info(f"Added {len(documents)} documents to collection")
        except Exception as e:
            logger.error(f"Error adding documents: {e}")
            raise
    
    def query(
        self,
        query_embeddings: List[List[float]],
        n_results: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Query the collection with embedding vectors.
        
        Args:
            query_embeddings: List of query embedding vectors
            n_results: Number of results to return. Defaults to config value.
        
        Returns:
            Dictionary containing query results with documents, distances, and metadata
        """
        n_results = n_results or settings.top_k_results
        
        try:
            results = self.collection.query(
                query_embeddings=query_embeddings,
                n_results=n_results
            )
            logger.info(f"Retrieved {n_results} results from collection")
            return results
        except Exception as e:
            logger.error(f"Error querying collection: {e}")
            raise
    
    def get_collection_count(self) -> int:
        """
        Get the total number of documents in the collection.
        
        Returns:
            Number of documents
        """
        return self.collection.count()
    
    def delete_collection(self) -> None:
        """
        Delete the entire collection. Use with caution.
        """
        try:
            self.client.delete_collection(name=self.collection_name)
            logger.warning(f"Collection '{self.collection_name}' deleted")
        except Exception as e:
            logger.error(f"Error deleting collection: {e}")
            raise
    
    def reset_database(self) -> None:
        """
        Reset the entire database. Use with extreme caution.
        """
        try:
            self.client.reset()
            logger.warning("Database reset completed")
            # Recreate collection after reset
            self.collection = self._get_or_create_collection()
        except Exception as e:
            logger.error(f"Error resetting database: {e}")
            raise
