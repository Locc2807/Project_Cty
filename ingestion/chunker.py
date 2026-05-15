"""
Semantic chunking implementation for intelligent text segmentation.
Maintains semantic boundaries rather than arbitrary character splits.
"""

from typing import List, Dict, Any, Optional
import logging
import hashlib
import json

from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker as LangChainSemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings  

from core.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SemanticChunker:
    """
    Implements semantic chunking to split documents at natural boundaries.
    Uses embeddings to determine semantic similarity between sentences.
    """
    
    def __init__(
        self,
        embedding_model: Optional[str] = None,
        breakpoint_threshold_type: str = "percentile",
        breakpoint_threshold_amount: Optional[float] = None
    ) -> None:
        """
        Initialize semantic chunker with embedding model.
        """
        
        self.embedding_model_name = "all-MiniLM-L6-v2"
        
        
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model_name
        )
        
        # Initialize semantic chunker
        try:
            self.chunker = LangChainSemanticChunker(
                embeddings=self.embeddings,
                breakpoint_threshold_type=breakpoint_threshold_type,
                breakpoint_threshold_amount=breakpoint_threshold_amount
            )
            logger.info(f"Semantic chunker initialized with {self.embedding_model_name}")
        except Exception as e:
            logger.error(f"Error initializing semantic chunker: {e}")
            raise
    
    def chunk_documents(
        self,
        documents: List[Document],
        add_metadata: bool = True,
        debug_file_path: Optional[str] = "debug_chunks.json"
    ) -> List[Document]:
        """
        Split documents into semantic chunks with metadata.
        """
        all_chunks: List[Document] = []
        
        for doc_idx, doc in enumerate(documents):
            try:
                # Split document using semantic chunker
                chunks = self.chunker.split_documents([doc])
                
                # Add metadata to each chunk
                for chunk_idx, chunk in enumerate(chunks):
                    if add_metadata:
                        chunk.metadata = self._create_chunk_metadata(
                            original_metadata=doc.metadata,
                            doc_index=doc_idx,
                            chunk_index=chunk_idx,
                            total_chunks=len(chunks),
                            chunk_text=chunk.page_content
                        )
                    
                    all_chunks.append(chunk)
                
                logger.info(
                    f"Document {doc_idx + 1} split into {len(chunks)} semantic chunks"
                )
                
            except Exception as e:
                logger.error(f"Error chunking document {doc_idx}: {e}")
                continue
        
        logger.info(f"Total chunks created: {len(all_chunks)}")
        
        if debug_file_path and len(all_chunks) > 0:
            self._export_to_file(all_chunks, debug_file_path)
            
        return all_chunks
    
    @staticmethod
    def _create_chunk_metadata(
        original_metadata: Dict[str, Any],
        doc_index: int,
        chunk_index: int,
        total_chunks: int,
        chunk_text: str
    ) -> Dict[str, Any]:
        """
        Create comprehensive metadata for each chunk.
        """
        # Generate unique chunk ID
        chunk_id = hashlib.md5(
            f"{original_metadata.get('source', 'unknown')}_{doc_index}_{chunk_index}".encode()
        ).hexdigest()
        
        metadata = {
            # Original document metadata
            **original_metadata,
            
            # Chunk-specific metadata
            "chunk_id": chunk_id,
            "chunk_index": chunk_index,
            "total_chunks": total_chunks,
            "doc_index": doc_index,
            "chunk_length": len(chunk_text),
            "chunk_word_count": len(chunk_text.split()),
        }
        
        return metadata
    
    def chunk_text(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Chunk raw text into semantic segments.
        """
        # Create a temporary document
        doc = Document(
            page_content=text,
            metadata=metadata or {}
        )
        
        return self.chunk_documents([doc])
    
    def _export_to_file(self, chunks: List[Document], filepath: str) -> None:
        """
        Lưu danh sách chunks ra file JSON để con người có thể kiểm tra.
        """
        output_data = []
        for i, chunk in enumerate(chunks):
            output_data.append({
                "chunk_number": i + 1,
                "metadata": chunk.metadata,
                "content": chunk.page_content
            })
            
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, ensure_ascii=False, indent=4)
            logger.info(f"Đã xuất chi tiết {len(chunks)} chunks ra file: {filepath}")
        except Exception as e:
            logger.error(f"Lỗi khi lưu file chunks: {e}")


class FallbackChunker:
    """
    Fallback chunker using character-based splitting.
    Used when semantic chunking is not available or fails.
    """
    
    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None
    ) -> None:
        """
        Initialize fallback chunker with fixed size parameters.
        """
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        
        self.chunker = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        logger.info(
            f"Fallback chunker initialized (size={self.chunk_size}, overlap={self.chunk_overlap})"
        )
    
    def chunk_documents(self, documents: List[Document], add_metadata: bool = True) -> List[Document]:
        """
        Split documents using character-based chunking.
        """
        all_chunks = self.chunker.split_documents(documents)
        logger.info(f"Total chunks created by fallback: {len(all_chunks)}")
        return all_chunks