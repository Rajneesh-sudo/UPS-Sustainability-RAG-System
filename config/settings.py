"""Configuration settings for UPS RAG System.

Centralizes all configuration parameters for easy management.
"""

# ============================================================================
# Model Configuration
# ============================================================================

# LLM Models
DEFAULT_OLLAMA_MODEL = "gemma2:2b"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEEPEVAL_MODEL = "gpt-4o-mini"

# Model Parameters
DEFAULT_TEMPERATURE = 0.3
DEFAULT_MAX_TOKENS = 500

# ============================================================================
# Retrieval Configuration
# ============================================================================

# Retrieval Strategy
DEFAULT_TOP_K = 10  # Number of chunks to retrieve
TOP_K_DISPLAY = 5   # Number of chunks to display in UI
OVERSAMPLE_FACTOR = 3  # For reranking (retrieve 3x more, then rerank)

# Embedding Models
EMBEDDING_MODEL = "gte-large"  # GTE-Large (best from Phase 5)
EMBEDDING_DIM = 1024  # GTE-Large dimension

# Vector Store
VECTOR_STORE_PATH = "data/vector_stores/milvus_gte_large.db"
COLLECTION_NAME = "ups_gte_large"

# ============================================================================
# DeepEval Configuration
# ============================================================================

# Quality Thresholds
FAITHFULNESS_THRESHOLD = 0.7
RELEVANCE_THRESHOLD = 0.7

# Evaluation Settings
DEEPEVAL_TIMEOUT = 30  # seconds
MAX_CONTEXT_LENGTH = 2000  # characters

# ============================================================================
# UI Configuration
# ============================================================================

# Gradio Settings
GRADIO_SERVER_NAME = "0.0.0.0"
GRADIO_SERVER_PORT = 7860
GRADIO_SHARE = False  # Set to True for public link

# Input Validation
MAX_QUESTION_LENGTH = 500  # characters
MIN_QUESTION_LENGTH = 3    # characters

# Display Settings
SOURCE_PREVIEW_LENGTH = 100  # characters to show in preview
CHUNK_DISPLAY_LIMIT = 5      # number of chunks to show in UI

# ============================================================================
# Feedback Configuration
# ============================================================================

FEEDBACK_FILE = "data/feedback/user_feedback.json"

# ============================================================================
# Logging Configuration
# ============================================================================

LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR
LOG_FORMAT = "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
