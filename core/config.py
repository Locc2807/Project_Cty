"""
Configuration management using Pydantic BaseSettings.
Loads environment variables and provides type-safe configuration access.
"""

from typing import Literal
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.
    Uses Pydantic for validation and type safety.
    """
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    # Google Configuration
    google_api_key: str = Field(..., description="Google API key for embeddings and LLM")
    
    # ChromaDB Configuration
    chroma_persist_directory: str = Field(
        default="./chroma_db",
        description="Directory path for ChromaDB persistent storage"
    )
    chroma_collection_name: str = Field(
        default="rag_documents",
        description="Name of the ChromaDB collection"
    )
    
    # Embedding Model Configuration
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="HuggingFace embedding model name"
    )
    embedding_dimension: int = Field(
        default=1536,
        description="Dimension of embedding vectors"
    )
    
    # LLM Configuration
    llm_model: str = Field(
        default="gemini-2.5-flash",
        description="Google Gemini model name"
    )
    llm_temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Temperature for LLM generation"
    )
    llm_max_tokens: int = Field(
        default=1000,
        gt=0,
        description="Maximum tokens for LLM response"
    )
    
    # Retrieval Configuration
    top_k_results: int = Field(
        default=5,
        gt=0,
        description="Number of top results to retrieve"
    )
    distance_metric: Literal["cosine", "l2", "ip"] = Field(
        default="cosine",
        description="Distance metric for similarity search"
    )
    
    # Chunking Configuration
    chunk_size: int = Field(
        default=1000,
        gt=0,
        description="Target size for text chunks"
    )
    chunk_overlap: int = Field(
        default=200,
        ge=0,
        description="Overlap between consecutive chunks"
    )
    
    # Data Directory
    data_directory: str = Field(
        default="./data",
        description="Directory containing documents to ingest"
    )


# Global settings instance
settings = Settings()
