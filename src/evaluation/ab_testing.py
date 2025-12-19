"""A/B Testing module for comparing different RAG and agent strategies.

This module implements LangSmith-based A/B testing to compare:
1. RAG with reranking vs without reranking
2. Different chunk sizes for document processing
3. Pattern-based vs LLM-based query classification

Uses LangSmith experiments for tracking and comparison.
"""

import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Optional
from langsmith import Client
from langsmith.evaluation import evaluate
from src.config import get_settings
from src.evaluation.evaluator import setup_langsmith_tracing


@dataclass
class ABTestResult:
    """Result of an A/B test comparison."""

    variant_a_name: str
    variant_b_name: str
    variant_a_scores: dict[str, float]
    variant_b_scores: dict[str, float]
    winner: str
    improvement_pct: float
    total_examples: int
    timestamp: str


@dataclass
class TestExample:
    """A single test example for A/B testing."""

    query: str
    expected_keywords: list[str]
    category: str


class ABTestingFramework:
    """Framework for running A/B tests on RAG and agent strategies."""

    def __init__(self):
        """Initialize the A/B testing framework."""
        setup_langsmith_tracing()
        settings = get_settings()
        self._client = Client(api_key=settings.langchain_api_key)
        self._project_name = settings.langchain_project

    def get_rag_test_examples(self) -> list[TestExample]:
        """Get test examples for RAG A/B testing.

        These examples are designed to match content in weather_guide.pdf which covers:
        - Weather patterns, air masses, fronts
        - Thunderstorms, tornadoes, hurricanes, winter weather
        - Weather forecasting methods and APIs
        - Climate zones and weather vs climate
        - Weather and health (heat/cold illness)
        - Weather terminology and emergency preparedness

        Returns:
            List of test examples with queries and expected keywords
        """
        return [
            TestExample(
                query="What are the four types of weather fronts?",
                expected_keywords=["cold", "warm", "front", "air mass"],
                category="document"
            ),
            TestExample(
                query="How do thunderstorms form and what are the safety tips?",
                expected_keywords=["thunderstorm", "moist", "shelter", "lightning"],
                category="document"
            ),
            TestExample(
                query="What is the Enhanced Fujita Scale for tornadoes?",
                expected_keywords=["tornado", "EF", "wind", "damage"],
                category="document"
            ),
            TestExample(
                query="How are hurricanes categorized by the Saffir-Simpson Scale?",
                expected_keywords=["hurricane", "category", "mph", "damage"],
                category="document"
            ),
            TestExample(
                query="What are the symptoms of heat stroke?",
                expected_keywords=["heat", "stroke", "temperature", "103"],
                category="document"
            ),
            TestExample(
                query="What is the difference between weather and climate?",
                expected_keywords=["weather", "climate", "short-term", "long-term"],
                category="document"
            ),
            TestExample(
                query="What are the major climate zones?",
                expected_keywords=["tropical", "temperate", "polar", "climate"],
                category="document"
            ),
            TestExample(
                query="What should be included in an emergency kit?",
                expected_keywords=["water", "food", "flashlight", "emergency"],
                category="document"
            ),
        ]

    def get_classification_test_examples(self) -> list[TestExample]:
        """Get test examples for classification A/B testing.

        Returns:
            List of test examples for query classification
        """
        return [
            TestExample(
                query="What's the weather in London?",
                expected_keywords=["weather"],
                category="weather"
            ),
            TestExample(
                query="Is it raining in Tokyo?",
                expected_keywords=["weather"],
                category="weather"
            ),
            TestExample(
                query="Temperature in New York",
                expected_keywords=["weather"],
                category="weather"
            ),
            TestExample(
                query="Search the document for climate information",
                expected_keywords=["document"],
                category="document"
            ),
            TestExample(
                query="What does the PDF say about storms?",
                expected_keywords=["document"],
                category="document"
            ),
            TestExample(
                query="Hello, how are you?",
                expected_keywords=["general"],
                category="general"
            ),
            TestExample(
                query="What can you help me with?",
                expected_keywords=["general"],
                category="general"
            ),
            TestExample(
                query="Compare weather in Paris and Berlin",
                expected_keywords=["weather"],
                category="weather"
            ),
        ]

    def _calculate_keyword_score(
        self,
        response: str,
        expected_keywords: list[str]
    ) -> float:
        """Calculate score based on keyword presence.

        Args:
            response: The response text
            expected_keywords: List of expected keywords

        Returns:
            Score from 0.0 to 1.0
        """
        if not response or not expected_keywords:
            return 0.0

        response_lower = response.lower()
        matches = sum(1 for kw in expected_keywords if kw.lower() in response_lower)
        return matches / len(expected_keywords)

    def _calculate_response_quality(self, response: str) -> float:
        """Calculate response quality score.

        Args:
            response: The response text

        Returns:
            Quality score from 0.0 to 1.0
        """
        if not response:
            return 0.0

        # Penalize error messages
        error_indicators = ["error", "failed", "could not", "no relevant"]
        for indicator in error_indicators:
            if indicator in response.lower():
                return 0.2

        # Score based on response length (reasonable length = better)
        length = len(response)
        if length < 50:
            length_score = 0.3
        elif length < 200:
            length_score = 0.7
        elif length < 1000:
            length_score = 1.0
        else:
            length_score = 0.8  # Very long might be too verbose

        return length_score

    def run_rag_reranking_ab_test(
        self,
        search_func_with_rerank: Callable[[str], str],
        search_func_without_rerank: Callable[[str], str],
    ) -> ABTestResult:
        """Run A/B test comparing RAG with and without reranking.

        Args:
            search_func_with_rerank: Search function with reranking enabled
            search_func_without_rerank: Search function without reranking

        Returns:
            ABTestResult with comparison metrics
        """
        examples = self.get_rag_test_examples()

        variant_a_scores = {"keyword_match": 0.0, "quality": 0.0, "latency": 0.0}
        variant_b_scores = {"keyword_match": 0.0, "quality": 0.0, "latency": 0.0}

        for example in examples:
            # Test Variant A: With Reranking
            start_a = time.time()
            response_a = search_func_with_rerank(example.query)
            latency_a = time.time() - start_a

            variant_a_scores["keyword_match"] += self._calculate_keyword_score(
                response_a, example.expected_keywords
            )
            variant_a_scores["quality"] += self._calculate_response_quality(response_a)
            variant_a_scores["latency"] += latency_a

            # Test Variant B: Without Reranking
            start_b = time.time()
            response_b = search_func_without_rerank(example.query)
            latency_b = time.time() - start_b

            variant_b_scores["keyword_match"] += self._calculate_keyword_score(
                response_b, example.expected_keywords
            )
            variant_b_scores["quality"] += self._calculate_response_quality(response_b)
            variant_b_scores["latency"] += latency_b

        # Average the scores
        n = len(examples)
        for key in variant_a_scores:
            variant_a_scores[key] /= n
            variant_b_scores[key] /= n

        # Determine winner (higher keyword_match + quality, lower latency is better)
        # Composite score: 40% keyword_match + 40% quality + 20% speed (inverted)
        score_a = (
            0.4 * variant_a_scores["keyword_match"] +
            0.4 * variant_a_scores["quality"] +
            0.2 * (1 / (1 + variant_a_scores["latency"]))
        )
        score_b = (
            0.4 * variant_b_scores["keyword_match"] +
            0.4 * variant_b_scores["quality"] +
            0.2 * (1 / (1 + variant_b_scores["latency"]))
        )

        if score_a >= score_b:
            winner = "With Reranking"
            improvement = ((score_a - score_b) / score_b * 100) if score_b > 0 else 0
        else:
            winner = "Without Reranking"
            improvement = ((score_b - score_a) / score_a * 100) if score_a > 0 else 0

        return ABTestResult(
            variant_a_name="With Reranking",
            variant_b_name="Without Reranking",
            variant_a_scores=variant_a_scores,
            variant_b_scores=variant_b_scores,
            winner=winner,
            improvement_pct=improvement,
            total_examples=n,
            timestamp=datetime.now().isoformat()
        )

    def run_classification_ab_test(
        self,
        pattern_classifier: Callable[[str], str],
        llm_classifier: Callable[[str], str],
    ) -> ABTestResult:
        """Run A/B test comparing pattern-based vs LLM classification.

        Args:
            pattern_classifier: Pattern-based classification function
            llm_classifier: LLM-based classification function

        Returns:
            ABTestResult with comparison metrics
        """
        examples = self.get_classification_test_examples()

        variant_a_scores = {"accuracy": 0.0, "latency": 0.0}
        variant_b_scores = {"accuracy": 0.0, "latency": 0.0}

        for example in examples:
            # Test Variant A: Pattern-based
            start_a = time.time()
            result_a = pattern_classifier(example.query)
            latency_a = time.time() - start_a

            # Check if classification matches expected category
            accuracy_a = 1.0 if example.category in result_a.lower() else 0.0
            variant_a_scores["accuracy"] += accuracy_a
            variant_a_scores["latency"] += latency_a

            # Test Variant B: LLM-based
            start_b = time.time()
            result_b = llm_classifier(example.query)
            latency_b = time.time() - start_b

            accuracy_b = 1.0 if example.category in result_b.lower() else 0.0
            variant_b_scores["accuracy"] += accuracy_b
            variant_b_scores["latency"] += latency_b

        # Average the scores
        n = len(examples)
        for key in variant_a_scores:
            variant_a_scores[key] /= n
            variant_b_scores[key] /= n

        # Determine winner (higher accuracy, lower latency)
        # Composite: 70% accuracy + 30% speed
        score_a = (
            0.7 * variant_a_scores["accuracy"] +
            0.3 * (1 / (1 + variant_a_scores["latency"]))
        )
        score_b = (
            0.7 * variant_b_scores["accuracy"] +
            0.3 * (1 / (1 + variant_b_scores["latency"]))
        )

        if score_a >= score_b:
            winner = "Pattern-based"
            improvement = ((score_a - score_b) / score_b * 100) if score_b > 0 else 0
        else:
            winner = "LLM-based"
            improvement = ((score_b - score_a) / score_a * 100) if score_a > 0 else 0

        return ABTestResult(
            variant_a_name="Pattern-based",
            variant_b_name="LLM-based",
            variant_a_scores=variant_a_scores,
            variant_b_scores=variant_b_scores,
            winner=winner,
            improvement_pct=improvement,
            total_examples=n,
            timestamp=datetime.now().isoformat()
        )

    def run_chunk_size_ab_test(
        self,
        small_chunk_search: Callable[[str], str],  # 500 chars
        large_chunk_search: Callable[[str], str],  # 1500 chars
    ) -> ABTestResult:
        """Run A/B test comparing different chunk sizes.

        Args:
            small_chunk_search: Search with 500 char chunks
            large_chunk_search: Search with 1500 char chunks

        Returns:
            ABTestResult with comparison metrics
        """
        examples = self.get_rag_test_examples()

        variant_a_scores = {"keyword_match": 0.0, "quality": 0.0, "latency": 0.0}
        variant_b_scores = {"keyword_match": 0.0, "quality": 0.0, "latency": 0.0}

        for example in examples:
            # Test Variant A: Small chunks (500)
            start_a = time.time()
            response_a = small_chunk_search(example.query)
            latency_a = time.time() - start_a

            variant_a_scores["keyword_match"] += self._calculate_keyword_score(
                response_a, example.expected_keywords
            )
            variant_a_scores["quality"] += self._calculate_response_quality(response_a)
            variant_a_scores["latency"] += latency_a

            # Test Variant B: Large chunks (1500)
            start_b = time.time()
            response_b = large_chunk_search(example.query)
            latency_b = time.time() - start_b

            variant_b_scores["keyword_match"] += self._calculate_keyword_score(
                response_b, example.expected_keywords
            )
            variant_b_scores["quality"] += self._calculate_response_quality(response_b)
            variant_b_scores["latency"] += latency_b

        # Average the scores
        n = len(examples)
        for key in variant_a_scores:
            variant_a_scores[key] /= n
            variant_b_scores[key] /= n

        # Composite score
        score_a = (
            0.4 * variant_a_scores["keyword_match"] +
            0.4 * variant_a_scores["quality"] +
            0.2 * (1 / (1 + variant_a_scores["latency"]))
        )
        score_b = (
            0.4 * variant_b_scores["keyword_match"] +
            0.4 * variant_b_scores["quality"] +
            0.2 * (1 / (1 + variant_b_scores["latency"]))
        )

        if score_a >= score_b:
            winner = "Small Chunks (500)"
            improvement = ((score_a - score_b) / score_b * 100) if score_b > 0 else 0
        else:
            winner = "Large Chunks (1500)"
            improvement = ((score_b - score_a) / score_a * 100) if score_a > 0 else 0

        return ABTestResult(
            variant_a_name="Small Chunks (500)",
            variant_b_name="Large Chunks (1500)",
            variant_a_scores=variant_a_scores,
            variant_b_scores=variant_b_scores,
            winner=winner,
            improvement_pct=improvement,
            total_examples=n,
            timestamp=datetime.now().isoformat()
        )

    def format_result(self, result: ABTestResult) -> str:
        """Format A/B test result for display.

        Args:
            result: The A/B test result

        Returns:
            Formatted string for display
        """
        output = []
        output.append("=" * 60)
        output.append("A/B TEST RESULTS")
        output.append("=" * 60)
        output.append(f"Timestamp: {result.timestamp}")
        output.append(f"Total Examples: {result.total_examples}")
        output.append("")
        output.append(f"Variant A: {result.variant_a_name}")
        for key, value in result.variant_a_scores.items():
            output.append(f"  - {key}: {value:.4f}")
        output.append("")
        output.append(f"Variant B: {result.variant_b_name}")
        for key, value in result.variant_b_scores.items():
            output.append(f"  - {key}: {value:.4f}")
        output.append("")
        output.append("-" * 60)
        output.append(f"WINNER: {result.winner}")
        output.append(f"Improvement: {result.improvement_pct:.2f}%")
        output.append("=" * 60)

        return "\n".join(output)


def run_reranking_ab_test() -> ABTestResult:
    """Convenience function to run reranking A/B test.

    Returns:
        A/B test result comparing reranking strategies
    """
    from src.tools.rag_tool import search_documents

    def with_reranking(query: str) -> str:
        return search_documents.invoke({
            "query": query,
            "top_k": 5,
            "use_reranking": True
        })

    def without_reranking(query: str) -> str:
        return search_documents.invoke({
            "query": query,
            "top_k": 5,
            "use_reranking": False
        })

    framework = ABTestingFramework()
    return framework.run_rag_reranking_ab_test(with_reranking, without_reranking)


def run_classification_ab_test() -> ABTestResult:
    """Convenience function to run classification A/B test.

    Returns:
        A/B test result comparing classification strategies
    """
    from src.agents.strategies import PatternBasedClassifier, LLMBasedClassifier

    pattern_classifier = PatternBasedClassifier()
    llm_classifier = LLMBasedClassifier()

    def pattern_classify(query: str) -> str:
        result = pattern_classifier.classify(query)
        # Convert QueryType enum to string value
        return result.query_type.value

    def llm_classify(query: str) -> str:
        result = llm_classifier.classify(query)
        # Convert QueryType enum to string value
        return result.query_type.value

    framework = ABTestingFramework()
    return framework.run_classification_ab_test(pattern_classify, llm_classify)


# Script entry point
if __name__ == "__main__":
    print("Running A/B Tests...")
    print("\n" + "=" * 60)
    print("TEST 1: RAG Reranking Comparison")
    print("=" * 60)

    try:
        result = run_reranking_ab_test()
        framework = ABTestingFramework()
        print(framework.format_result(result))
    except Exception as e:
        print(f"Reranking test skipped (requires documents): {e}")

    print("\n" + "=" * 60)
    print("TEST 2: Query Classification Comparison")
    print("=" * 60)

    try:
        result = run_classification_ab_test()
        framework = ABTestingFramework()
        print(framework.format_result(result))
    except Exception as e:
        print(f"Classification test error: {e}")
