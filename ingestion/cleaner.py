"""
Data cleaning utilities for text preprocessing.
Removes noise, normalizes formatting, and prepares text for chunking.
"""

import re
from typing import List
import logging

from langchain_core.documents import Document

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataCleaner:
    """
    Cleans and normalizes text data before chunking and embedding.
    Implements various text preprocessing strategies.
    """
    
    # Common PII patterns (basic implementation)
    PII_PATTERNS = {
        "email": r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
        "phone": r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
        "ssn": r'\b\d{3}-\d{2}-\d{4}\b',
    }
    
    def __init__(
        self,
        remove_extra_whitespace: bool = True,
        remove_special_chars: bool = False,
        normalize_unicode: bool = True,
        remove_urls: bool = False,
        mask_pii: bool = False
    ) -> None:
        """
        Initialize DataCleaner with cleaning options.
        
        Args:
            remove_extra_whitespace: Remove extra spaces, tabs, and newlines
            remove_special_chars: Remove special characters (keep alphanumeric and basic punctuation)
            normalize_unicode: Normalize unicode characters
            remove_urls: Remove URLs from text
            mask_pii: Mask potential PII (emails, phone numbers, SSN)
        """
        self.remove_extra_whitespace = remove_extra_whitespace
        self.remove_special_chars = remove_special_chars
        self.normalize_unicode = normalize_unicode
        self.remove_urls = remove_urls
        self.mask_pii = mask_pii
    
    def clean_text(self, text: str) -> str:
        """
        Apply all enabled cleaning operations to text.
        
        Args:
            text: Raw text to clean
        
        Returns:
            Cleaned text
        """
        if not text or not isinstance(text, str):
            return ""
        
        cleaned = text
        
        # Normalize unicode
        if self.normalize_unicode:
            cleaned = self._normalize_unicode(cleaned)
        
        # Remove URLs
        if self.remove_urls:
            cleaned = self._remove_urls(cleaned)
        
        # Mask PII
        if self.mask_pii:
            cleaned = self._mask_pii(cleaned)
        
        # Remove special characters
        if self.remove_special_chars:
            cleaned = self._remove_special_chars(cleaned)
        
        # Remove extra whitespace (usually done last)
        if self.remove_extra_whitespace:
            cleaned = self._remove_extra_whitespace(cleaned)
        
        return cleaned.strip()
    
    def clean_documents(self, documents: List[Document]) -> List[Document]:
        """
        Clean text content of multiple documents.
        
        Args:
            documents: List of Document objects to clean
        
        Returns:
            List of cleaned Document objects
        """
        cleaned_docs = []
        
        for doc in documents:
            try:
                cleaned_content = self.clean_text(doc.page_content)
                
                # Only keep documents with meaningful content
                if cleaned_content and len(cleaned_content.strip()) > 10:
                    cleaned_doc = Document(
                        page_content=cleaned_content,
                        metadata=doc.metadata.copy()
                    )
                    cleaned_docs.append(cleaned_doc)
                else:
                    logger.warning(f"Skipping document with insufficient content after cleaning")
                    
            except Exception as e:
                logger.error(f"Error cleaning document: {e}")
                continue
        
        logger.info(f"Cleaned {len(cleaned_docs)} documents")
        return cleaned_docs
    
    @staticmethod
    def _normalize_unicode(text: str) -> str:
        """Normalize unicode characters to ASCII equivalents where possible."""
        import unicodedata
        return unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('utf-8')
    
    @staticmethod
    def _remove_extra_whitespace(text: str) -> str:
        """Remove extra whitespace, tabs, and multiple newlines."""
        # Replace multiple spaces with single space
        text = re.sub(r' +', ' ', text)
        # Replace multiple newlines with double newline
        text = re.sub(r'\n\s*\n+', '\n\n', text)
        # Remove tabs
        text = text.replace('\t', ' ')
        return text
    
    @staticmethod
    def _remove_special_chars(text: str) -> str:
        """Remove special characters, keeping alphanumeric and basic punctuation."""
        # Keep letters, numbers, spaces, and basic punctuation
        return re.sub(r'[^a-zA-Z0-9\s.,!?;:\-\'"()\[\]{}]', '', text)
    
    @staticmethod
    def _remove_urls(text: str) -> str:
        """Remove URLs from text."""
        url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        return re.sub(url_pattern, '[URL]', text)
    
    def _mask_pii(self, text: str) -> str:
        """Mask potential PII in text."""
        masked = text
        
        for pii_type, pattern in self.PII_PATTERNS.items():
            masked = re.sub(pattern, f'[{pii_type.upper()}]', masked)
        
        return masked
    
    @staticmethod
    def remove_formatting_artifacts(text: str) -> str:
        """
        Remove common formatting artifacts from document conversion.
        
        Args:
            text: Text with potential artifacts
        
        Returns:
            Text with artifacts removed
        """
        # Remove page numbers (common pattern)
        text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
        
        # Remove headers/footers (repeated lines)
        lines = text.split('\n')
        if len(lines) > 3:
            # Simple heuristic: remove first and last line if very short
            if len(lines[0]) < 50:
                lines = lines[1:]
            if len(lines[-1]) < 50:
                lines = lines[:-1]
        
        return '\n'.join(lines)
