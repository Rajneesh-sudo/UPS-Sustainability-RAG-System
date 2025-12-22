#!/usr/bin/env python3
"""Gradio web interface for UPS RAG System.

Simple, deployment-ready UI for asking questions about UPS's GRI Report.
"""

import json
import os
import time
from pathlib import Path
from functools import lru_cache

import gradio as gr
from dotenv import load_dotenv
from loguru import logger

from scripts.rag_demo import setup_pipeline

# Load environment variables from .env
load_dotenv()


# Global pipeline (initialized once)
pipeline = None


def initialize_pipeline():
    """Initialize RAG pipeline once at startup."""
    global pipeline
    if pipeline is None:
        logger.info("Initializing RAG pipeline...")
        
        # Use existing setup (retrieval already configured correctly)
        pipeline = setup_pipeline(model_choice="gemma2:2b")
        
        # Swap to GPT-4o-mini for better markdown formatting
        from src.generation.providers.openai_provider import OpenAILLM
        from src.generation.answer_generator import AnswerGenerator
        
        logger.info("Swapping to GPT-4o-mini for generation...")
        api_key = os.getenv("OPENAI_API_KEY")  # Loaded from .env at startup
        llm = OpenAILLM(api_key=api_key, model="gpt-4o-mini", default_temperature=0.3)
        pipeline.generator = AnswerGenerator(llm, model_name="gpt-4o-mini")
        logger.info("Pipeline ready with GPT-4o-mini!")
    
    return pipeline


def _convert_citations_to_interactive(answer: str, sources: list) -> str:
    """Convert citations like [page_X_chunk_Y] to interactive collapsible links.
    
    Also converts markdown to HTML to preserve formatting (bullets, bold, etc.)
    
    Args:
        answer: Answer text with markdown and citations in brackets
        sources: List of source chunks
        
    Returns:
        HTML string with rendered markdown and interactive citation links
    """
    import re
    import markdown
    
    # Create a lookup dict from chunk_id to chunk text
    chunk_lookup = {chunk.metadata.chunk_id: chunk.text for chunk in sources}
    
    logger.info(f"Citation converter: Available chunks = {list(chunk_lookup.keys())}")
    
    # Find all citations in original answer
    citation_pattern = r'\[page_\d+_chunk_\d+\]'
    all_citations_raw = re.findall(citation_pattern, answer)
    all_citation_ids = [c.strip('[]') for c in all_citations_raw]
    logger.info(f"Citation converter: Found {len(all_citation_ids)} citations in answer = {all_citation_ids}")
    
    # Check which citations are missing
    missing = [c for c in all_citation_ids if c not in chunk_lookup]
    if missing:
        logger.warning(f"Citation converter: {len(missing)} citations NOT in retrieved chunks: {missing}")
    
    def replace_citation(match):
        citation = match.group(0)
        chunk_id = citation.strip('[]')
        
        # Use HTML comment as placeholder (won't be affected by markdown)
        placeholder = f"<!--CITE:{chunk_id}-->"
        
        return placeholder
    
    # Step 1: Replace citations with HTML comment placeholders
    answer_with_placeholders = re.sub(citation_pattern, replace_citation, answer)
    
    # Step 2: Convert markdown to HTML
    html_answer = markdown.markdown(answer_with_placeholders, extensions=['nl2br'])
    
    # Step 3: Replace HTML comment placeholders with interactive citations
    def restore_citation(match):
        chunk_id = match.group(1)
        chunk_text = chunk_lookup.get(chunk_id, "Source not found")
        chunk_text_escaped = chunk_text.replace('<', '&lt;').replace('>', '&gt;')
        
        html = f'''<span class="citation-link" style="color: #0066cc; cursor: pointer; text-decoration: underline; font-weight: 500;" 
                    onclick="this.nextElementSibling.style.display = this.nextElementSibling.style.display === 'none' ? 'block' : 'none'">
                    [{chunk_id}]
                </span><span class="citation-content" style="display: none; margin: 10px 0 10px 0; padding: 10px; background: #f5f5f5; border-left: 3px solid #0066cc; border-radius: 4px;">
                    <strong>Source: {chunk_id}</strong><br/>
                    <span style="margin-top: 5px; white-space: pre-wrap; display: block;">{chunk_text_escaped}</span>
                </span>'''
        
        return html
    
    # Match HTML comments created as placeholders
    placeholder_pattern = r'<!--CITE:(page_\d+_chunk_\d+)-->'
    answer_with_links = re.sub(placeholder_pattern, restore_citation, html_answer)
    
    return answer_with_links


@lru_cache(maxsize=50)
def query_rag(question: str) -> tuple:
    """Query the RAG system and return formatted response.
    
    Uses LRU cache (maxsize=50) to cache recent queries. Repeated questions
    return cached results instantly without calling OpenAI API again.
    
    Args:
        question: User's question
        
    Returns:
        Tuple of (answer, sources_html, metrics_html, context_text)
        - context_text is plain text for DeepEval evaluation
    """
    if not question or not question.strip():
        return "Please enter a question.", "", "", ""
    
    try:
        # Get pipeline
        pipe = initialize_pipeline()
        
        # Query
        logger.info(f"Query: {question}")
        response = pipe.query(question, top_k=10)
        
        # Get model name from generator
        model_name = pipe.generator.model_name
        
        # Format answer
        answer = response.answer
        
        # Convert citations to interactive links (pass ALL retrieved chunks, not just displayed ones)
        logger.info(f"Converting citations - have {len(response.sources)} source chunks available")
        answer_with_links = _convert_citations_to_interactive(answer, response.sources)
        
        # Extract plain text context for DeepEval (from top chunks)
        from config import CHUNK_DISPLAY_LIMIT, SOURCE_PREVIEW_LENGTH
        
        context_text = "\n\n".join([
            f"[{chunk.metadata.chunk_id}]\n{chunk.text}" 
            for chunk in response.sources[:CHUNK_DISPLAY_LIMIT]
        ])
        
        # Format sources as expandable HTML
        sources_html = "<div style='margin-top: 20px;'>"
        sources_html += f"<h3>Retrieved Sources (Top {CHUNK_DISPLAY_LIMIT})</h3>"
        
        for i, (chunk, score) in enumerate(zip(response.sources[:CHUNK_DISPLAY_LIMIT], response.retrieval_scores[:CHUNK_DISPLAY_LIMIT]), 1):
            chunk_id = chunk.metadata.chunk_id
            chunk_type = chunk.metadata.chunk_type
            preview = chunk.text[:SOURCE_PREVIEW_LENGTH].replace("\n", " ") + "..."
            
            sources_html += f"""
            <details style='margin-bottom: 10px; padding: 10px; background: #f5f5f5; border-radius: 5px;'>
                <summary style='cursor: pointer; font-weight: bold;'>
                    {i}. [{chunk_id}] ({chunk_type}) - Score: {score:.3f}
                </summary>
                <div style='margin-top: 10px; padding: 10px; background: white; border-radius: 5px;'>
                    <p style='margin: 0; white-space: pre-wrap;'>{chunk.text}</p>
                </div>
            </details>
            """
        
        sources_html += "</div>"
        
        # Format metrics
        metrics_html = f"""
        <div style='margin-top: 20px; padding: 15px; background: #e8f4f8; border-radius: 5px;'>
            <h3>Performance Metrics</h3>
            <ul style='list-style: none; padding: 0;'>
                <li><b>LLM Used:</b> {model_name}</li>
                <li><b>Retrieval Time:</b> {response.retrieval_time_ms:.0f}ms</li>
                <li><b>Generation Time:</b> {response.generation_time_ms:.0f}ms</li>
                <li><b>Total Time:</b> {response.total_time_ms:.0f}ms</li>
                <li><b>Citations:</b> {len(response.citations)} - {', '.join(response.citations)}</li>
            </ul>
        </div>
        """
        
        return answer_with_links, sources_html, metrics_html, context_text
        
    except Exception as e:
        logger.error(f"Query failed: {e}")
        return f"Error: {str(e)}", "", "", ""


def evaluate_quality(question: str, answer: str, context_text: str) -> str:
    """Evaluate answer quality using DeepEval (optional, on-demand).
    
    Args:
        question: Original question
        answer: Generated answer  
        context_text: Retrieved context (plain text from chunks)
        
    Returns:
        HTML with DeepEval metrics
    """
    if not question or not answer:
        return "<p>No answer to evaluate. Ask a question first.</p>"
    
    try:
        from src.evaluation.deepeval_metrics import evaluate_answer_quality
        from config import DEEPEVAL_MODEL, MAX_CONTEXT_LENGTH
        
        logger.info("Running DeepEval evaluation...")
        
        # Limit context length
        context = context_text[:MAX_CONTEXT_LENGTH] if context_text else "No context"
        
        faith_score, rel_score, details_html = evaluate_answer_quality(
            question=question,
            answer=answer,
            context=context,
            model=DEEPEVAL_MODEL
        )
        
        logger.info(f"DeepEval scores - Faithfulness: {faith_score:.2f}, Relevance: {rel_score:.2f}")
        return details_html
        
    except Exception as e:
        logger.error(f"DeepEval evaluation failed: {e}")
        return f"<p style='color: red;'>Evaluation failed: {str(e)}</p>"


def save_feedback(question: str, answer: str, rating: float, comments: str) -> str:
    """Save user feedback to JSON file.
    
    Args:
        question: Original question
        answer: Generated answer
        rating: Star rating (1-5)
        comments: User comments
        
    Returns:
        Confirmation message
    """
    if not question or not answer:
        return "No query to rate. Please ask a question first."
    
    # Create feedback directory
    feedback_dir = Path("data/feedback")
    feedback_dir.mkdir(parents=True, exist_ok=True)
    
    # Feedback entry
    feedback_entry = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "question": question,
        "answer": answer,
        "rating": rating,
        "comments": comments.strip() if comments else ""
    }
    
    # Load existing feedback
    feedback_file = feedback_dir / "user_feedback.json"
    if feedback_file.exists():
        with open(feedback_file) as f:
            feedback_data = json.load(f)
    else:
        feedback_data = {"feedback": []}
    
    # Append new feedback
    feedback_data["feedback"].append(feedback_entry)
    
    # Save
    with open(feedback_file, "w") as f:
        json.dump(feedback_data, f, indent=2)
    
    logger.info(f"Feedback saved: rating={rating}, question='{question[:50]}...'")
    
    return f"✓ Thank you! Feedback saved ({len(feedback_data['feedback'])} total)"


def create_interface():
    """Create Gradio interface."""
    
    with gr.Blocks(title="UPS RAG System") as demo:
        gr.Markdown("""
        # UPS RAG System
        ### Ask questions about UPS's 2024 GRI Sustainability Report
        
        **Powered by**: GTE-Large + Reranking (MRR 92%) + GPT-4o-mini/Ollama (Gemma2:2b)
        """)
        
        with gr.Row():
            with gr.Column(scale=2):
                question_input = gr.Textbox(
                    label="Your Question",
                    placeholder="e.g., What is UPS's carbon neutrality goal?",
                    lines=2
                )
                
                submit_btn = gr.Button("Ask Question", variant="primary", size="lg")
                
                gr.Markdown("""
                **Example Questions**:
                - What is UPS's carbon neutrality goal?
                - How much did renewable electricity usage change from 2023 to 2024?
                - What are UPS's main sustainability initiatives?
                - How does UPS measure environmental performance?
                """)
        
        gr.Markdown("### Answer")
        with gr.Row():
            with gr.Column():
                answer_output = gr.HTML(
                    value="<p style='font-style: italic;'>Your answer will appear here...</p>"
                )
        
        with gr.Row():
            with gr.Column():
                sources_output = gr.HTML(label="Sources")
        
        with gr.Row():
            with gr.Column():
                metrics_output = gr.HTML(label="Metrics")
        
        # Hidden state for context (used by DeepEval)
        context_state = gr.State(value="")
        
        # DeepEval Evaluation (optional)
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Optional: Evaluate Answer Quality (DeepEval)")
                evaluate_btn = gr.Button("Evaluate Answer Quality", variant="secondary", size="sm")
                deepeval_output = gr.HTML(label="Quality Metrics")
        
        # Feedback section
        gr.Markdown("### 💬 Feedback")
        
        with gr.Row():
            with gr.Column(scale=1):
                rating_slider = gr.Slider(
                    minimum=1,
                    maximum=5,
                    step=1,
                    value=3,
                    label="Rate this answer (1 = Poor, 5 = Excellent)"
                )
            
            with gr.Column(scale=2):
                feedback_text = gr.Textbox(
                    label="How can we improve?",
                    placeholder="Optional: Tell us what was missing or incorrect...",
                    lines=2
                )
        
        with gr.Row():
            submit_feedback_btn = gr.Button("Submit Feedback", variant="secondary")
            feedback_status = gr.Textbox(label="Status", interactive=False, visible=True)
        
        # Event handlers
        submit_btn.click(
            fn=query_rag,
            inputs=[question_input],
            outputs=[answer_output, sources_output, metrics_output, context_state]
        )
        
        question_input.submit(
            fn=query_rag,
            inputs=[question_input],
            outputs=[answer_output, sources_output, metrics_output, context_state]
        )
        
        evaluate_btn.click(
            fn=evaluate_quality,
            inputs=[question_input, answer_output, context_state],
            outputs=[deepeval_output]
        )
        
        submit_feedback_btn.click(
            fn=save_feedback,
            inputs=[question_input, answer_output, rating_slider, feedback_text],
            outputs=[feedback_status]
        )
    
    return demo


if __name__ == "__main__":
    logger.info("Starting UPS RAG Gradio interface...")
    
    # Create and launch
    demo = create_interface()
    
    # Launch with sharing enabled for easy access
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,  # Set to True for public link
        show_error=True
    )
