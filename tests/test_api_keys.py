"""Test script to verify API keys and LLM connectivity.

Tests:
1. OpenAI API key
2. Anthropic API key
3. Ollama connectivity (if server running)
4. Basic generation
5. JSON generation
"""

import os
from dotenv import load_dotenv
from loguru import logger

from src.generation.providers.openai_provider import OpenAILLM
from src.generation.providers.claude_provider import ClaudeLLM
from src.generation.providers.ollama_provider import OllamaLLM


def test_openai():
    """Test OpenAI connectivity."""
    logger.info("Testing OpenAI API...")
    
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.error("OPENAI_API_KEY not found in .env")
        return False
    
    try:
        llm = OpenAILLM(api_key=api_key, model="gpt-4o-mini")
        
        # Test basic generation
        response = llm.generate("Say 'Hello, World!' and nothing else.")
        logger.info(f"OpenAI basic generation successful: {response}")
        
        # Test JSON generation
        json_response = llm.generate_json(
            prompt='Generate a simple JSON with keys "status" and "message"',
            system_prompt="Return only valid JSON.",
        )
        logger.info(f"OpenAI JSON generation successful: {json_response}")
        
        return True
        
    except Exception as e:
        logger.error(f"OpenAI test failed: {e}")
        return False


def test_anthropic():
    """Test Anthropic connectivity."""
    logger.info("Testing Anthropic API...")
    
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        logger.error("ANTHROPIC_API_KEY not found in .env")
        return False
    
    try:
        llm = ClaudeLLM(api_key=api_key, model="claude-3-5-haiku-20241022")
        
        # Test basic generation
        response = llm.generate("Say 'Hello from Claude!' and nothing else.")
        logger.info(f"Anthropic basic generation successful: {response}")
        
        # Test JSON generation
        json_response = llm.generate_json(
            prompt='Generate a simple JSON with keys "status" and "message"',
            system_prompt="Return only valid JSON.",
        )
        logger.info(f"Anthropic JSON generation successful: {json_response}")
        
        return True
        
    except Exception as e:
        logger.error(f"Anthropic test failed: {e}")
        return False


def test_ollama():
    """Test Ollama connectivity."""
    logger.info("Testing Ollama (local)...")
    
    try:
        llm = OllamaLLM(model="gemma3:latest")  # Assuming gemma3 is pulled
        
        # Test basic generation
        response = llm.generate("Say 'Hello from Llama!' and nothing else.")
        logger.info(f"Ollama basic generation successful: {response[:100]}...")
        
        # Test JSON generation
        json_response = llm.generate_json(
            prompt='Generate a simple JSON with keys "status" and "message"',
        )
        logger.info(f"Ollama JSON generation successful: {json_response}")
        
        return True
        
    except Exception as e:
        logger.warning(f"Ollama test failed (server may not be running): {e}")
        return None  # Not a failure, just not available


def main():
    """Run all API tests."""
    load_dotenv()
    
    logger.info("API Key & LLM Verification Test")
    logger.info("=" * 50)
    
    results = {
        "OpenAI": test_openai(),
        "Anthropic": test_anthropic(),
        "Ollama": test_ollama(),
    }
    
    logger.info("=" * 50)
    logger.info("Results:")
    for provider, result in results.items():
        if result is True:
            logger.info(f"{provider}: Working")
        elif result is False:
            logger.error(f"{provider}: Failed")
        else:
            logger.warning(f"{provider}: Not available")


if __name__ == "__main__":
    main()
