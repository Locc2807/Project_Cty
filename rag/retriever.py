"""
Retriever for querying ChromaDB and fetching relevant documents.
Implements similarity search with configurable parameters.
"""

from typing import List, Dict, Any, Optional
import logging

from core.vector_db import VectorDBManager
from core.config import settings
from .embeddings import EmbeddingManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Retriever:
    """
    Retrieves relevant documents from ChromaDB based on query similarity.
    Uses cosine distance for similarity measurement.
    """
    
    def __init__(
        self,
        vector_db: Optional[VectorDBManager] = None,
        embedding_manager: Optional[EmbeddingManager] = None,
        top_k: Optional[int] = None
    ) -> None:
        """
        Initialize retriever with vector database and embedding manager.
        
        Args:
            vector_db: VectorDBManager instance. Creates new if None.
            embedding_manager: EmbeddingManager instance. Creates new if None.
            top_k: Number of results to retrieve. Defaults to config value.
        """
        self.vector_db = vector_db or VectorDBManager()
        self.embedding_manager = embedding_manager or EmbeddingManager()
        self.top_k = top_k or settings.top_k_results
        
        logger.info(f"Retriever initialized (top_k={self.top_k})")
    
    def retrieve(
        self,
        query: str,
        n_results: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Query string
            n_results: Number of results to return. Defaults to top_k.
        
        Returns:
            List of dictionaries containing document text, metadata, and distance
        """
        n_results = n_results or self.top_k
        
        try:
            # Generate query embedding
            query_embedding = self.embedding_manager.embed_query(query)
            
            # Query vector database
            results = self.vector_db.query(
                query_embeddings=[query_embedding],
                n_results=n_results
            )
            
            # Format results
            formatted_results = self._format_results(results)
            
            logger.info(f"Retrieved {len(formatted_results)} documents for query")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error retrieving documents: {e}")
            raise
    
    @staticmethod
    def _format_results(raw_results: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Format raw ChromaDB results into structured list.
        
        Args:
            raw_results: Raw results from ChromaDB query
        
        Returns:
            List of formatted result dictionaries
        """
        formatted = []
        
        # ChromaDB returns results as lists within lists
        documents = raw_results.get("documents", [[]])[0]
        metadatas = raw_results.get("metadatas", [[]])[0]
        distances = raw_results.get("distances", [[]])[0]
        ids = raw_results.get("ids", [[]])[0]
        
        for i, doc in enumerate(documents):
            formatted.append({
                "id": ids[i] if i < len(ids) else None,
                "document": doc,
                "metadata": metadatas[i] if i < len(metadatas) else {},
                "distance": distances[i] if i < len(distances) else None,
                "similarity_score": 1 - distances[i] if i < len(distances) else None
            })
        
        return formatted
    
    def retrieve_with_scores(
        self,
        query: str,
        n_results: Optional[int] = None,
        score_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve documents with similarity scores above threshold.
        
        Args:
            query: Query string
            n_results: Number of results to return
            score_threshold: Minimum similarity score (0-1). None means no filtering.
        
        Returns:
            List of documents with scores above threshold
        """
        results = self.retrieve(query, n_results)
        
        if score_threshold is not None:
            results = [
                r for r in results
                if r.get("similarity_score", 0) >= score_threshold
            ]
            logger.info(
                f"Filtered to {len(results)} documents above "
                f"threshold {score_threshold}"
            )
        
        return results
    
    def get_context_string(
        self,
        query: str,
        n_results: Optional[int] = None,
        include_metadata: bool = True
    ) -> str:
        """
        Retrieve documents and format as a single context string.
        
        Args:
            query: Query string
            n_results: Number of results to retrieve
            include_metadata: Whether to include metadata in context
        
        Returns:
            Formatted context string
        """
        results = self.retrieve(query, n_results)
        
        context_parts = []
        for i, result in enumerate(results, 1):
            doc_text = result["document"]
            
            if include_metadata:
                metadata = result.get("metadata", {})
                source = metadata.get("source", "Unknown")
                context_parts.append(
                    f"[Document {i} - Source: {source}]\n{doc_text}\n"
                )
            else:
                context_parts.append(f"[Document {i}]\n{doc_text}\n")
        
        return "\n".join(context_parts)
