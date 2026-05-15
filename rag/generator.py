"""
LLM-based answer generation using retrieved context.
Implements RAG prompt template and response generation.
"""

from typing import List, Dict, Any, Optional
import logging

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage

from core.config import settings
from .retriever import Retriever

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Generator:
    """
    Generates answers using LLM with retrieved context.
    Implements RAG pattern with structured prompts.
    """
    
    # Default RAG system prompt
    DEFAULT_SYSTEM_PROMPT = """You are a helpful AI assistant that answers questions based on the provided context.

Instructions:
1. Use ONLY the information from the provided context to answer the question
2. If the context doesn't contain enough information, say so clearly
3. Cite specific parts of the context when possible
4. Be concise but comprehensive
5. If you're uncertain, express that uncertainty

Context:
{context}
"""
    
    DEFAULT_HUMAN_PROMPT = """Based on the context provided above, please answer the following question:

Question: {question}

Answer:"""
    
    def __init__(
        self,
        retriever: Optional[Retriever] = None,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None
    ) -> None:
        """
        Initialize generator with LLM and retriever.
        
        Args:
            retriever: Retriever instance. Creates new if None.
            model_name: OpenAI model name. Defaults to config value.
            temperature: LLM temperature. Defaults to config value.
            max_tokens: Maximum tokens for response. Defaults to config value.
            system_prompt: Custom system prompt. Uses default if None.
        """
        self.retriever = retriever or Retriever()
        self.model_name = model_name or settings.llm_model
        self.temperature = temperature if temperature is not None else settings.llm_temperature
        self.max_tokens = max_tokens or settings.llm_max_tokens
        self.system_prompt = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        
        # Initialize LLM
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.7,
            max_tokens=1000,
            google_api_key=settings.google_api_key
        )
        
        logger.info(
            f"Generator initialized with model: {self.model_name} "
            f"(temp={self.temperature}, max_tokens={self.max_tokens})"
        )
    
    def generate(
        self,
        question: str,
        n_results: Optional[int] = None,
        return_context: bool = False
    ) -> Dict[str, Any]:
        """
        Generate answer for a question using RAG.
        
        Args:
            question: User question
            n_results: Number of documents to retrieve
            return_context: Whether to return retrieved context
        
        Returns:
            Dictionary containing answer and optionally context
        """
        try:
            # Retrieve relevant context
            context = self.retriever.get_context_string(
                query=question,
                n_results=n_results,
                include_metadata=True
            )
            
            if not context.strip():
                logger.warning("No context retrieved for question")
                return {
                    "answer": "I couldn't find any relevant information to answer your question.",
                    "context": [] if return_context else None
                }
            
            # Format prompts
            system_message = SystemMessage(
                content=self.system_prompt.format(context=context)
            )
            human_message = HumanMessage(
                content=self.DEFAULT_HUMAN_PROMPT.format(question=question)
            )
            
            # Generate response
            response = self.llm.invoke([system_message, human_message])
            answer = response.content
            
            logger.info("Generated answer for question")
            
            result = {"answer": answer}
            
            if return_context:
                retrieved_docs = self.retriever.retrieve(question, n_results)
                result["context"] = retrieved_docs
            
            return result
            
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            raise
    
    def generate_with_sources(
        self,
        question: str,
        n_results: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Generate answer with source citations.
        
        Args:
            question: User question
            n_results: Number of documents to retrieve
        
        Returns:
            Dictionary containing answer and sources
        """
        result = self.generate(
            question=question,
            n_results=n_results,
            return_context=True
        )
        
        # Extract sources from context
        sources = []
        if result.get("context"):
            for doc in result["context"]:
                metadata = doc.get("metadata", {})
                source_info = {
                    "source": metadata.get("source", "Unknown"),
                    "chunk_id": metadata.get("chunk_id"),
                    "similarity_score": doc.get("similarity_score")
                }
                sources.append(source_info)
        
        result["sources"] = sources
        return result
    
    def stream_generate(self, question: str, n_results: Optional[int] = None):
        """
        Generate answer with streaming for real-time output.
        
        Args:
            question: User question
            n_results: Number of documents to retrieve
        
        Yields:
            Chunks of generated text
        """
        try:
            # Retrieve context
            context = self.retriever.get_context_string(
                query=question,
                n_results=n_results,
                include_metadata=True
            )
            
            if not context.strip():
                yield "I couldn't find any relevant information to answer your question."
                return
            
            # Format prompts
            system_message = SystemMessage(
                content=self.system_prompt.format(context=context)
            )
            human_message = HumanMessage(
                content=self.DEFAULT_HUMAN_PROMPT.format(question=question)
            )
            
            # Stream response
            for chunk in self.llm.stream([system_message, human_message]):
                if chunk.content:
                    yield chunk.content
                    
        except Exception as e:
            logger.error(f"Error in streaming generation: {e}")
            yield f"Error: {str(e)}"
