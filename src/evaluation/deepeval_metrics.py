"""Quick DeepEval integration for answer quality metrics.

Provides faithfulness and answer relevance scores using DeepEval.
"""

from typing import Tuple
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase


def evaluate_answer_quality(
    question: str,
    answer: str,
    context: str,
    model: str = "gpt-4o-mini"
) -> Tuple[float, float, str]:
    """Evaluate answer using DeepEval metrics.
    
    Args:
        question: User's question
        answer: Generated answer
        context: Retrieved context
        model: LLM to use for evaluation
        
    Returns:
        Tuple of (faithfulness_score, relevance_score, details_html)
    """
    # Create test case
    test_case = LLMTestCase(
        input=question,
        actual_output=answer,
        retrieval_context=[context]
    )
    
    # Evaluate faithfulness (grounded in context)
    try:
        faithfulness_metric = FaithfulnessMetric(
            threshold=0.7,
            model=model,
            include_reason=True
        )
        faithfulness_metric.measure(test_case)
        faithfulness_score = faithfulness_metric.score
        faithfulness_reason = faithfulness_metric.reason
    except Exception as e:
        faithfulness_score = 0.0
        faithfulness_reason = f"Evaluation failed: {str(e)}"
    
    # Evaluate answer relevance (addresses question)
    try:
        relevance_metric = AnswerRelevancyMetric(
            threshold=0.7,
            model=model,
            include_reason=True
        )
        relevance_metric.measure(test_case)
        relevance_score = relevance_metric.score
        relevance_reason = relevance_metric.reason
    except Exception as e:
        relevance_score = 0.0
        relevance_reason = f"Evaluation failed: {str(e)}"
    
    # Format as HTML
    details_html = f"""
    <div style='margin-top: 10px; padding: 15px; background: #f0f8ff; border-radius: 5px; border-left: 4px solid #4a90e2;'>
        <h4>DeepEval Quality Metrics</h4>
        
        <div style='margin-top: 10px;'>
            <b>Faithfulness:</b> {faithfulness_score:.2f} 
            <span style='color: {"green" if faithfulness_score >= 0.7 else "orange"};'>
                {"✓ PASS" if faithfulness_score >= 0.7 else "⚠ NEEDS IMPROVEMENT"}
            </span>
            <p style='margin: 5px 0; font-size: 0.9em; color: #666;'>{faithfulness_reason}</p>
        </div>
        
        <div style='margin-top: 10px;'>
            <b>Answer Relevance:</b> {relevance_score:.2f}
            <span style='color: {"green" if relevance_score >= 0.7 else "orange"};'>
                {"✓ PASS" if relevance_score >= 0.7 else "⚠ NEEDS IMPROVEMENT"}
            </span>
            <p style='margin: 5px 0; font-size: 0.9em; color: #666;'>{relevance_reason}</p>
        </div>
    </div>
    """
    
    return faithfulness_score, relevance_score, details_html

