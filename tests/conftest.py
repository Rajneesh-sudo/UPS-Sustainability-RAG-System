"""Pytest configuration and shared fixtures."""

import pytest
from pathlib import Path


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Get project root directory."""
    return Path(__file__).parent.parent


@pytest.fixture(scope="session")
def test_data_dir(project_root) -> Path:
    """Get test data directory."""
    return project_root / "tests" / "fixtures"


@pytest.fixture(scope="session")
def sample_pdf_path(test_data_dir) -> Path:
    """Get sample PDF path."""
    return test_data_dir / "sample.pdf"
