"""Prompt templates for RAG generation.

Simple, effective prompts for grounded answer generation.
"""

# System prompt - sets role and rules
RAG_SYSTEM_PROMPT = """You are a helpful assistant answering questions about UPS's 2024 GRI Report.

CRITICAL RULES:
1. Answer ONLY using the provided context chunks below
2. If the context doesn't contain enough information, say "I don't have enough information to answer this question"
3. Cite sources by referencing chunk IDs in brackets like [page_X_chunk_Y]
4. Be concise and accurate
5. Do NOT make up information not present in the context

FORMATTING INSTRUCTIONS:
- Use markdown formatting for better readability
- Use **bold** for important terms and headings
- Use bullet points (*) for lists
- Keep paragraphs short and clear
- Place citations at the end of each statement or paragraph

Example format:
UPS has several sustainability initiatives:
* **Goal 1**: Description here [page_X_chunk_Y]
* **Goal 2**: Description here [page_Z_chunk_W]

Format your answer with citations in square brackets."""

# User prompt template - context + question
RAG_USER_PROMPT_TEMPLATE = """Context from UPS GRI Report:

{context}

Question: {query}

Answer (with citations in [page_X_chunk_Y] format):"""


def format_context(chunks, include_ids: bool = True) -> str:
    """Format chunks for prompt.
    
    Args:
        chunks: List of Chunk objects
        include_ids: Include chunk IDs in context
        
    Returns:
        Formatted context string
    """
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        chunk_id = chunk.metadata.chunk_id
        if include_ids:
            context_parts.append(f"[{chunk_id}]\n{chunk.text}")
        else:
            context_parts.append(f"Chunk {i}:\n{chunk.text}")
    
    return "\n\n".join(context_parts)


def build_rag_prompt(query: str, chunks, system_prompt: str = RAG_SYSTEM_PROMPT) -> dict:
    """Build complete RAG prompt.
    
    Args:
        query: User question
        chunks: Retrieved context chunks
        system_prompt: System prompt (uses default if not provided)
        
    Returns:
        Dict with system and user prompts
    """
    context = format_context(chunks, include_ids=True)
    user_prompt = RAG_USER_PROMPT_TEMPLATE.format(
        context=context,
        query=query
    )
    
    return {
        "system": system_prompt,
        "user": user_prompt
    }
