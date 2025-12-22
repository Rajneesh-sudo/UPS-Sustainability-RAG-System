"""Tests for OpenAI LLM provider."""

import pytest
from unittest.mock import Mock, MagicMock
import json

from src.generation.providers.openai_provider import OpenAILLM


class TestOpenAILLM:
    """Test OpenAI provider implementation."""
    
    def test_initialization(self):
        """Should initialize with API key and model."""
        llm = OpenAILLM(api_key="test_key", model="gpt-4o")
        
        assert llm.model_name == "gpt-4o"
        assert llm.default_temperature == 0.0
        assert llm.default_max_tokens == 1000
    
    def test_model_name_property(self):
        """Should return correct model name."""
        llm = OpenAILLM(api_key="test_key", model="gpt-4o-mini")
        
        assert llm.model_name == "gpt-4o-mini"
    
    def test_generate_with_prompt_only(self, monkeypatch):
        """Should generate text from prompt."""
        # Mock OpenAI client
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="Test response"))]
        
        mock_client = Mock()
        mock_client.chat.completions.create = Mock(return_value=mock_response)
        
        llm = OpenAILLM(api_key="test_key", model="gpt-4o")
        llm.client = mock_client
        
        result = llm.generate("Test prompt")
        
        assert result == "Test response"
        assert mock_client.chat.completions.create.called
    
    def test_generate_with_context(self, monkeypatch):
        """Should include context in system message."""
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="Test response"))]
        
        mock_client = Mock()
        mock_client.chat.completions.create = Mock(return_value=mock_response)
        
        llm = OpenAILLM(api_key="test_key", model="gpt-4o")
        llm.client = mock_client
        
        result = llm.generate("Test prompt", context="Test context")
        
        # Check that create was called with context in messages
        call_args = mock_client.chat.completions.create.call_args
        messages = call_args.kwargs["messages"]
        
        assert len(messages) == 2
        assert "Test context" in messages[0]["content"]
        assert result == "Test response"
    
    def test_generate_json_with_valid_response(self):
        """Should parse valid JSON response."""
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content='{"key": "value"}'))]
        
        mock_client = Mock()
        mock_client.chat.completions.create = Mock(return_value=mock_response)
        
        llm = OpenAILLM(api_key="test_key", model="gpt-4o")
        llm.client = mock_client
        
        result = llm.generate_json("Test prompt")
        
        assert result == {"key": "value"}
        
        # Verify JSON mode was requested
        call_args = mock_client.chat.completions.create.call_args
        assert call_args.kwargs["response_format"] == {"type": "json_object"}
    
    def test_generate_json_with_system_prompt(self):
        """Should include system prompt in messages."""
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content='{"result": "ok"}'))]
        
        mock_client = Mock()
        mock_client.chat.completions.create = Mock(return_value=mock_response)
        
        llm = OpenAILLM(api_key="test_key", model="gpt-4o")
        llm.client = mock_client
        
        result = llm.generate_json("Test prompt", system_prompt="System instructions")
        
        call_args = mock_client.chat.completions.create.call_args
        messages = call_args.kwargs["messages"]
        
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == "System instructions"
        assert result == {"result": "ok"}
    
    def test_generate_json_invalid_json_raises_error(self):
        """Should raise ValueError for invalid JSON."""
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="Not JSON"))]
        
        mock_client = Mock()
        mock_client.chat.completions.create = Mock(return_value=mock_response)
        
        llm = OpenAILLM(api_key="test_key", model="gpt-4o")
        llm.client = mock_client
        
        with pytest.raises(ValueError, match="Invalid JSON"):
            llm.generate_json("Test prompt")
