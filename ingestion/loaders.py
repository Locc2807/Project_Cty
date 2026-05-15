"""
Document loader factory implementing the Factory Pattern.
Dynamically selects appropriate loader based on file extension.
"""

from typing import List, Optional
from pathlib import Path
import logging

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    JSONLoader
)
from langchain_core.documents import Document

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentLoaderFactory:
    """
    Factory class to create appropriate document loaders based on file type.
    Supports PDF, DOCX, TXT, and JSON files.
    """
    
    # Mapping of file extensions to loader classes
    LOADER_MAPPING = {
        ".pdf": PyPDFLoader,
        ".docx": Docx2txtLoader,
        ".doc": Docx2txtLoader,
        ".txt": lambda file_path: TextLoader(file_path, encoding="utf-8"), 
        ".json": JSONLoader,
    }
    
    @classmethod
    def load_document(cls, file_path: str) -> List[Document]:
        """
        Load a document using the appropriate loader based on file extension.
        
        Args:
            file_path: Path to the document file
        
        Returns:
            List of LangChain Document objects
        
        Raises:
            ValueError: If file type is not supported
            FileNotFoundError: If file does not exist
        """
        path = Path(file_path)
        
        # Check if file exists
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Get file extension
        extension = path.suffix.lower()
        
        # Get appropriate loader class
        loader_class = cls.LOADER_MAPPING.get(extension)
        
        if loader_class is None:
            supported_types = ", ".join(cls.LOADER_MAPPING.keys())
            raise ValueError(
                f"Unsupported file type: {extension}. "
                f"Supported types: {supported_types}"
            )
        
        try:
            # Special handling for JSON files
            if extension == ".json":
                loader = loader_class(
                    file_path=str(path),
                    jq_schema=".",
                    text_content=False
                )
            else:
                loader = loader_class(str(path))
            
            # Load documents
            documents = loader.load()
            logger.info(f"Loaded {len(documents)} document(s) from {file_path}")
            
            # Add source metadata
            for doc in documents:
                if "source" not in doc.metadata:
                    doc.metadata["source"] = str(path.name)
                doc.metadata["file_type"] = extension
            
            return documents
            
        except Exception as e:
            logger.error(f"Error loading document {file_path}: {e}")
            raise
    
    @classmethod
    def load_directory(cls, directory_path: str) -> List[Document]:
        """
        Load all supported documents from a directory.
        
        Args:
            directory_path: Path to directory containing documents
        
        Returns:
            List of all loaded Document objects
        """
        dir_path = Path(directory_path)
        
        if not dir_path.exists() or not dir_path.is_dir():
            raise ValueError(f"Invalid directory path: {directory_path}")
        
        all_documents: List[Document] = []
        supported_extensions = cls.LOADER_MAPPING.keys()
        
        # Iterate through all files in directory
        for file_path in dir_path.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
                try:
                    documents = cls.load_document(str(file_path))
                    all_documents.extend(documents)
                except Exception as e:
                    logger.warning(f"Skipping {file_path.name}: {e}")
                    continue
        
        logger.info(f"Loaded total of {len(all_documents)} documents from {directory_path}")
        return all_documents
    
    @classmethod
    def get_supported_extensions(cls) -> List[str]:
        """
        Get list of supported file extensions.
        
        Returns:
            List of supported file extensions
        """
        return list(cls.LOADER_MAPPING.keys())
