"""Unit tests for A/B testing framework.

Tests the A/B testing functionality for comparing RAG strategies.
"""

import pytest
from unittest.mock import patch, MagicMock
from src.evaluation.ab_testing import (
    ABTestingFramework,
    ABTestResult,
    TestExample,
)


class TestABTestingFramework:
    """Test cases for A/B testing framework."""

    def test_get_rag_test_examples(self):
        """Test that RAG test examples are properly structured."""
        framework = ABTestingFramework()
        examples = framework.get_rag_test_examples()

        assert len(examples) > 0
        for example in examples:
            assert isinstance(example, TestExample)
            assert example.query
            assert example.expected_keywords
            assert example.category == "document"

    def test_get_classification_test_examples(self):
        """Test that classification test examples cover all categories."""
        framework = ABTestingFramework()
        examples = framework.get_classification_test_examples()

        categories = {ex.category for ex in examples}
        assert "weather" in categories
        assert "document" in categories
        assert "general" in categories

    def test_calculate_keyword_score_full_match(self):
        """Test keyword scoring with full match."""
        framework = ABTestingFramework()

        response = "The weather pattern shows temperature and precipitation changes."
        keywords = ["weather", "pattern", "temperature", "precipitation"]

        score = framework._calculate_keyword_score(response, keywords)
        assert score == 1.0

    def test_calculate_keyword_score_partial_match(self):
        """Test keyword scoring with partial match."""
        framework = ABTestingFramework()

        response = "The weather is sunny today."
        keywords = ["weather", "pattern", "temperature", "precipitation"]

        score = framework._calculate_keyword_score(response, keywords)
        assert score == 0.25  # 1 out of 4 keywords

    def test_calculate_keyword_score_no_match(self):
        """Test keyword scoring with no match."""
        framework = ABTestingFramework()

        response = "Hello, how can I help you?"
        keywords = ["weather", "pattern", "temperature"]

        score = framework._calculate_keyword_score(response, keywords)
        assert score == 0.0

    def test_calculate_keyword_score_empty_response(self):
        """Test keyword scoring with empty response."""
        framework = ABTestingFramework()

        score = framework._calculate_keyword_score("", ["weather"])
        assert score == 0.0

    def test_calculate_response_quality_good_response(self):
        """Test quality scoring with good response."""
        framework = ABTestingFramework()

        response = "The thunderstorm forms when warm, moist air rises rapidly. " * 5
        score = framework._calculate_response_quality(response)

        assert score >= 0.7

    def test_calculate_response_quality_short_response(self):
        """Test quality scoring with short response."""
        framework = ABTestingFramework()

        response = "Yes."
        score = framework._calculate_response_quality(response)

        assert score == 0.3

    def test_calculate_response_quality_error_response(self):
        """Test quality scoring with error response."""
        framework = ABTestingFramework()

        response = "Error: Could not find any relevant documents."
        score = framework._calculate_response_quality(response)

        assert score == 0.2

    def test_calculate_response_quality_empty(self):
        """Test quality scoring with empty response."""
        framework = ABTestingFramework()

        score = framework._calculate_response_quality("")
        assert score == 0.0

    def test_run_rag_reranking_ab_test(self):
        """Test running RAG reranking A/B test."""
        framework = ABTestingFramework()

        # Mock search functions
        def mock_with_rerank(query: str) -> str:
            return f"Found relevant weather pattern information about {query}. Temperature and precipitation data included."

        def mock_without_rerank(query: str) -> str:
            return f"Some results for {query}."

        result = framework.run_rag_reranking_ab_test(
            mock_with_rerank,
            mock_without_rerank
        )

        assert isinstance(result, ABTestResult)
        assert result.variant_a_name == "With Reranking"
        assert result.variant_b_name == "Without Reranking"
        assert result.total_examples > 0
        assert result.winner in ["With Reranking", "Without Reranking"]
        assert "keyword_match" in result.variant_a_scores
        assert "quality" in result.variant_a_scores
        assert "latency" in result.variant_a_scores

    def test_run_classification_ab_test(self):
        """Test running classification A/B test."""
        framework = ABTestingFramework()

        # Mock classifiers
        def mock_pattern_classifier(query: str) -> str:
            if "weather" in query.lower():
                return "weather"
            elif "document" in query.lower() or "pdf" in query.lower():
                return "document"
            return "general"

        def mock_llm_classifier(query: str) -> str:
            # Simulate slightly worse accuracy
            if "weather" in query.lower() and "london" in query.lower():
                return "weather"
            elif "document" in query.lower():
                return "document"
            return "general"

        result = framework.run_classification_ab_test(
            mock_pattern_classifier,
            mock_llm_classifier
        )

        assert isinstance(result, ABTestResult)
        assert result.variant_a_name == "Pattern-based"
        assert result.variant_b_name == "LLM-based"
        assert "accuracy" in result.variant_a_scores
        assert "latency" in result.variant_a_scores

    def test_run_chunk_size_ab_test(self):
        """Test running chunk size A/B test."""
        framework = ABTestingFramework()

        def mock_small_chunk(query: str) -> str:
            return f"Small chunk result for {query} with weather pattern data."

        def mock_large_chunk(query: str) -> str:
            return f"Large chunk result for {query} with detailed weather pattern and temperature information."

        result = framework.run_chunk_size_ab_test(
            mock_small_chunk,
            mock_large_chunk
        )

        assert isinstance(result, ABTestResult)
        assert "Small Chunks" in result.variant_a_name
        assert "Large Chunks" in result.variant_b_name

    def test_format_result(self):
        """Test result formatting."""
        framework = ABTestingFramework()

        result = ABTestResult(
            variant_a_name="Variant A",
            variant_b_name="Variant B",
            variant_a_scores={"metric1": 0.8, "metric2": 0.9},
            variant_b_scores={"metric1": 0.7, "metric2": 0.85},
            winner="Variant A",
            improvement_pct=10.5,
            total_examples=10,
            timestamp="2024-01-15T10:00:00"
        )

        formatted = framework.format_result(result)

        assert "A/B TEST RESULTS" in formatted
        assert "Variant A" in formatted
        assert "Variant B" in formatted
        assert "WINNER: Variant A" in formatted
        assert "10.50%" in formatted
        assert "Total Examples: 10" in formatted


class TestABTestResult:
    """Test cases for ABTestResult dataclass."""

    def test_ab_test_result_creation(self):
        """Test creating an ABTestResult."""
        result = ABTestResult(
            variant_a_name="Test A",
            variant_b_name="Test B",
            variant_a_scores={"score": 0.9},
            variant_b_scores={"score": 0.8},
            winner="Test A",
            improvement_pct=12.5,
            total_examples=5,
            timestamp="2024-01-15"
        )

        assert result.variant_a_name == "Test A"
        assert result.variant_b_name == "Test B"
        assert result.winner == "Test A"
        assert result.improvement_pct == 12.5
        assert result.total_examples == 5


class TestTestExample:
    """Test cases for TestExample dataclass."""

    def test_test_example_creation(self):
        """Test creating a TestExample."""
        example = TestExample(
            query="What is the weather?",
            expected_keywords=["weather", "temperature"],
            category="weather"
        )

        assert example.query == "What is the weather?"
        assert "weather" in example.expected_keywords
        assert example.category == "weather"
