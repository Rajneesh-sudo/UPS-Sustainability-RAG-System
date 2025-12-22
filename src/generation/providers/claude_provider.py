"""Anthropic/Claude LLM provider implementation.

Implements BaseLLM protocol for Anthropic Claude models with support for
both standard generation and structured JSON output.
"""

from typing import Optional, Dict, Any
import json

from anthropic import Anthropic
from loguru import logger

from src.core.interfaces import BaseLLM


class ClaudeLLM(BaseLLM):
    """Anthropic Claude LLM provider with JSON mode support."""
    
    def __init__(
        self,
        api_key: str,
        model: str = "claude-3-5-sonnet-20241022",
        default_temperature: float = 0.0,
        default_max_tokens: int = 1000,
    ):
        """Initialize Claude LLM.
        
        Args:
            api_key: Anthropic API key
            model: Model name (claude-3-5-sonnet, claude-3-opus, claude-3-haiku)
            default_temperature: Default sampling temperature
            default_max_tokens: Default max tokens
        """
        self.client = Anthropic(api_key=api_key)
        self._model = model
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens
        logger.info(f"Initialized ClaudeLLM with model: {model}")
    
    def generate(
        self,
        prompt: str,
        context: Optional[str] = None,
        temperature: float = None,
        max_tokens: int = None,
    ) -> str:
        """Generate response from Claude.
        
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
        
        # Construct system message (string format for Claude API)
        system_message = ""
        if context:
            system_message = f"Answer the question based on the following context:\n\n{context}"
        
        try:
            # Build API call parameters
            api_params = {
                "model": self._model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
            
            # Add system message if present
            if system_message:
                api_params["system"] = system_message
            
            response = self.client.messages.create(**api_params)
            
            return response.content[0].text
            
        except Exception as e:
            logger.error(f"Claude generation error: {e}")
            raise
    
    def generate_json(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
    ) -> Dict[str, Any]:
        """Generate structured JSON response.
        
        Claude doesn't have native JSON mode yet, so we use careful prompting
        and parsing. Future: Could use tool use for structured output.
        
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
        # Enhance prompt for JSON reliability
        json_instructions = "\n\nIMPORTANT: Return ONLY valid JSON. No markdown, no explanations, just JSON."
        enhanced_prompt = prompt + json_instructions
        
        # Construct system message
        system_message = system_prompt if system_prompt else "You are a helpful assistant that returns JSON."
        system_message += " Always return valid JSON only."
        
        try:
            response = self.client.messages.create(
                model=self._model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system_message,
                messages=[
                    {"role": "user", "content": enhanced_prompt}
                ],
            )
            
            content = response.content[0].text
            
            # Try to extract JSON if wrapped in markdown
            if "```json" in content:
                # Extract JSON from markdown code block
                start = content.find("```json") + 7
                end = content.find("```", start)
                content = content[start:end].strip()
            elif "```" in content:
                # Extract from generic code block
                start = content.find("```") + 3
                end = content.find("```", start)
                content = content[start:end].strip()
            
            return json.loads(content)
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {e}")
            raise ValueError(f"Invalid JSON from Claude: {e}")
        except Exception as e:
            logger.error(f"Claude JSON generation error: {e}")
            raise
    
    @property
    def model_name(self) -> str:
        """Return the model name."""
        return self._model
