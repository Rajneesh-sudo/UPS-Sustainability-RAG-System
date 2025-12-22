#!/usr/bin/env python3
"""Debug script to test negative example generation."""

import os
from dotenv import load_dotenv
from loguru import logger

from src.evaluation.query_generator import SyntheticQueryGenerator
from src.generation.providers.openai_provider import OpenAILLM

load_dotenv()

# Test with GPT-4o-mini
llm = OpenAILLM(
    api_key=os.getenv("OPENAI_API_KEY"),
    model="gpt-4o-mini"
)

generator = SyntheticQueryGenerator(llm=llm)

logger.info("Testing negative example generation...")
negatives = generator.generate_negative_examples(
    domain="UPS sustainability and GRI report",
    count=5
)

logger.info(f"Generated {len(negatives)} negative examples")

for i, neg in enumerate(negatives, 1):
    print(f"\n{i}. {neg.query}")
    print(f"   Answer: {neg.ground_truth_answer}")
    print(f"   Type: {neg.query_type}, Difficulty: {neg.difficulty}")
