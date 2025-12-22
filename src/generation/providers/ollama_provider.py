"""Ollama LLM provider implementation.

Implements BaseLLM protocol for Ollama (local LLM server) with support for
Llama 3.3, Qwen 2.5, Mistral, and other open-source models.
"""

from typing import Optional, Dict, Any
import json

import ollama
from loguru import logger

from src.core.interfaces import BaseLLM


class OllamaLLM(BaseLLM):
    """Ollama LLM provider for local open-source models."""
    
    def __init__(
        self,
        model: str = "gemma3:latest",
        base_url: str = "http://localhost:11434",
        default_temperature: float = 0.0,
        default_max_tokens: int = 1000,
    ):
        """Initialize Ollama LLM.
        
        Args:
            model: Model name (llama3.3, qwen2.5, mistral, etc.)
            base_url: Ollama server URL
            default_temperature: Default sampling temperature
            default_max_tokens: Default max tokens (context window limit)
        """
        self._model = model
        self.base_url = base_url
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens
        
        # Set client base URL
        self.client = ollama.Client(host=base_url)
        
        logger.info(f"Initialized OllamaLLM with model: {model} at {base_url}")
    
    def generate(
        self,
        prompt: str,
        context: Optional[str] = None,
        temperature: float = None,
        max_tokens: int = None,
    ) -> str:
        """Generate response from Ollama.
        
        Args:
            prompt: User prompt/question
            context: Optional context from retrieved docs
            temperature: Sampling temperature (uses default if None)
            max_tokens: Maximum tokens to generate (uses default if None)
            
        Returns:
            Generated text
        """
        temperature = temperature if temperature is not None else self.default_temperature
        max_tokens = max_tokens if max_tokens is not None else self.default_max_tokens
        
        # Construct full prompt
        full_prompt = prompt
        if context:
            full_prompt = f"Context:\n{context}\n\nQuestion: {prompt}\n\nAnswer based on the context above:"
        
        try:
            response = self.client.generate(
                model=self._model,
                prompt=full_prompt,
                options={
                    "temperature": temperature,
                    "num_predict": max_tokens,
                },
            )
            
            return response['response']
            
        except Exception as e:
            logger.error(f"Ollama generation error: {e}")
            raise
    
    def generate_json(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
    ) -> Dict[str, Any]:
        """Generate structured JSON response.
        
        Ollama doesn't have native JSON mode for all models, so we use
        careful prompting and parsing with format: "json".
        
        Args:
            prompt: User prompt
            system_prompt: Optional system instructions
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            Parsed JSON as dictionary
            
        Raises:
            ValueError: If response is not valid JSON
        """
        # Construct full prompt with JSON instructions
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
        
        full_prompt += "\n\nReturn ONLY valid JSON, no other text."
        
        try:
            response = self.client.generate(
                model=self._model,
                prompt=full_prompt,
                format="json",  # Ollama JSON mode
                options={
                    "temperature": temperature,
                    "num_predict": max_tokens,
                },
            )
            
            content = response['response']
            
            # Try to parse directly
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                # Try to extract JSON if wrapped
                if "{" in content and "}" in content:
                    start = content.find("{")
                    end = content.rfind("}") + 1
                    content = content[start:end]
                    return json.loads(content)
                else:
                    raise
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {e}")
            raise ValueError(f"Invalid JSON from Ollama: {e}")
        except Exception as e:
            logger.error(f"Ollama JSON generation error: {e}")
            raise
    
    @property
    def model_name(self) -> str:
        """Return the model name."""
        return self._model
