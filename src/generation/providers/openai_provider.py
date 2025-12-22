"""OpenAI LLM provider implementation.

Implements BaseLLM protocol for OpenAI models with support for
both standard generation and structured JSON output.
"""

from typing import Optional, Dict, Any
import json

from openai import OpenAI
from loguru import logger

from src.core.interfaces import BaseLLM


class OpenAILLM(BaseLLM):
    """OpenAI LLM provider with native JSON mode support."""
    
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o",
        default_temperature: float = 0.0,
        default_max_tokens: int = 1000,
    ):
        """Initialize OpenAI LLM.
        
        Args:
            api_key: OpenAI API key
            model: Model name (gpt-4o, gpt-4o-mini, gpt-4-turbo, etc.)
            default_temperature: Default sampling temperature
            default_max_tokens: Default max tokens
        """
        self.client = OpenAI(api_key=api_key)
        self._model = model
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens
        logger.info(f"Initialized OpenAILLM with model: {model}")
    
    def generate(
        self,
        prompt: str,
        context: Optional[str] = None,
        temperature: float = None,
        max_tokens: int = None,
    ) -> str:
        """Generate response from OpenAI.
        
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
        
        # Construct messages
        messages = []
        
        if context:
            messages.append({
                "role": "system",
                "content": f"Answer the question based on the following context:\n\n{context}"
            })
        
        messages.append({
            "role": "user",
            "content": prompt
        })
        
        try:
            response = self.client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"OpenAI generation error: {e}")
            raise
    
    def generate_json(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
    ) -> Dict[str, Any]:
        """Generate structured JSON response using native JSON mode.
        
        OpenAI's native JSON mode ensures valid JSON output.
        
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
        messages = []
        
        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt
            })
        
        messages.append({
            "role": "user",
            "content": prompt
        })
        
        try:
            response = self.client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},  # Native JSON mode
            )
            
            content = response.choices[0].message.content
            return json.loads(content)
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {e}")
            raise ValueError(f"Invalid JSON from OpenAI: {e}")
        except Exception as e:
            logger.error(f"OpenAI JSON generation error: {e}")
            raise
    
    @property
    def model_name(self) -> str:
        """Return the model name."""
        return self._model
