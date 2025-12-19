"""LangSmith evaluation for the Weather/RAG agent.

This module implements LangSmith-based evaluation:
1. Tracing: All LLM calls are automatically traced
2. Evaluation: Custom evaluators for response quality
3. Datasets: Test datasets for systematic evaluation

Implements: "Evaluate the LLM's response using LangSmith"
"""

import os
from typing import Any, Optional
from langsmith import Client
from langsmith.evaluation import evaluate
from src.agents.graph import WeatherRAGAgent
from src.config import get_settings


def setup_langsmith_tracing() -> None:
    """Configure LangSmith tracing environment variables.

    This ensures all LangChain/LangGraph operations are traced.
    """
    settings = get_settings()

    os.environ["LANGCHAIN_TRACING_V2"] = str(settings.langchain_tracing_v2).lower()
    os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key or ""
    os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project


class LangSmithEvaluator:
    """LangSmith evaluation manager for the Weather/RAG agent."""

    def __init__(self):
        """Initialize the evaluator with LangSmith client."""
        setup_langsmith_tracing()
        settings = get_settings()
        self._client = Client(api_key=settings.langchain_api_key)
        self._project_name = settings.langchain_project

    def create_dataset(
        self,
        dataset_name: str,
        examples: list[dict[str, Any]],
        description: Optional[str] = None,
    ) -> str:
        """Create a LangSmith dataset for evaluation.

        Args:
            dataset_name: Name for the dataset
            examples: List of example dicts with 'input' and 'output' keys
            description: Optional description

        Returns:
            Dataset ID
        """
        dataset = self._client.create_dataset(
            dataset_name=dataset_name,
            description=description or f"Evaluation dataset for {self._project_name}",
        )

        for example in examples:
            self._client.create_example(
                inputs={"query": example["input"]},
                outputs={"expected_output": example.get("output", "")},
                dataset_id=dataset.id,
            )

        return dataset.id

    def get_default_test_examples(self) -> list[dict[str, Any]]:
        """Get default test examples for evaluation.

        These examples are designed to work with the weather_guide.pdf document
        which covers weather patterns, phenomena, safety, and forecasting.

        Returns:
            List of test examples covering weather and document queries
        """
        return [
            # Weather API queries (real-time weather)
            {
                "input": "What's the weather in London?",
                "output": "weather information for London temperature",
                "category": "weather",
            },
            {
                "input": "Is it raining in Tokyo?",
                "output": "weather conditions for Tokyo precipitation",
                "category": "weather",
            },
            {
                "input": "Temperature in New York City",
                "output": "temperature information for NYC degrees",
                "category": "weather",
            },
            # Document RAG queries (weather_guide.pdf content)
            {
                "input": "What are the four types of weather fronts?",
                "output": "cold front warm front stationary occluded air mass",
                "category": "document",
            },
            {
                "input": "How are hurricanes categorized?",
                "output": "hurricane category saffir simpson scale wind mph damage",
                "category": "document",
            },
            {
                "input": "What should I do during a tornado?",
                "output": "tornado basement shelter safety interior room",
                "category": "document",
            },
            {
                "input": "What are the symptoms of heat stroke?",
                "output": "heat stroke temperature body emergency 103",
                "category": "document",
            },
            # General queries
            {
                "input": "Hello, what can you do?",
                "output": "greeting and capabilities weather document",
                "category": "general",
            },
            {
                "input": "Thank you for your help",
                "output": "polite acknowledgment",
                "category": "general",
            },
        ]

    def run_agent_for_evaluation(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Run the agent and return output for evaluation.

        Args:
            inputs: Dict with 'query' key

        Returns:
            Dict with 'output' key containing agent response
        """
        agent = WeatherRAGAgent()
        response = agent.query(inputs["query"])
        return {"output": response}

    def evaluate_relevance(self, run, example) -> dict[str, Any]:
        """Custom evaluator: Check if response is relevant to query.

        Args:
            run: The LangSmith run
            example: The example being evaluated

        Returns:
            Evaluation result dict
        """
        output = run.outputs.get("output", "") if run.outputs else ""

        # Simple relevance check - response should not be empty
        is_relevant = len(output) > 10

        return {
            "key": "relevance",
            "score": 1.0 if is_relevant else 0.0,
            "comment": "Response is relevant" if is_relevant else "Response is too short or empty",
        }

    def evaluate_correctness(self, run, example) -> dict[str, Any]:
        """Custom evaluator: Check response correctness.

        Args:
            run: The LangSmith run
            example: The example being evaluated

        Returns:
            Evaluation result dict
        """
        output = run.outputs.get("output", "") if run.outputs else ""
        expected = example.outputs.get("expected_output", "") if example.outputs else ""

        # Check if key concepts from expected are in output
        expected_words = set(expected.lower().split())
        output_lower = output.lower()

        matches = sum(1 for word in expected_words if word in output_lower)
        score = matches / len(expected_words) if expected_words else 0.0

        return {
            "key": "correctness",
            "score": score,
            "comment": f"Matched {matches}/{len(expected_words)} expected concepts",
        }

    def run_evaluation(
        self,
        dataset_name: Optional[str] = None,
        use_default_examples: bool = True,
    ) -> dict[str, Any]:
        """Run full evaluation suite on the agent.

        Args:
            dataset_name: Name of existing dataset or new dataset to create
            use_default_examples: Whether to use default test examples

        Returns:
            Evaluation results summary
        """
        dataset_name = dataset_name or f"{self._project_name}-eval-dataset"

        # Create dataset if using default examples
        if use_default_examples:
            examples = self.get_default_test_examples()
            try:
                # Try to get existing dataset
                self._client.read_dataset(dataset_name=dataset_name)
            except Exception:
                # Create new dataset
                self.create_dataset(dataset_name, examples)

        # Run evaluation with custom evaluators
        results = evaluate(
            self.run_agent_for_evaluation,
            data=dataset_name,
            evaluators=[
                self.evaluate_relevance,
                self.evaluate_correctness,
            ],
            experiment_prefix=f"{self._project_name}-eval",
        )

        return {
            "dataset": dataset_name,
            "results": results,
            "project": self._project_name,
        }


def run_evaluation(dataset_name: Optional[str] = None) -> dict[str, Any]:
    """Convenience function to run evaluation.

    Args:
        dataset_name: Optional dataset name

    Returns:
        Evaluation results
    """
    evaluator = LangSmithEvaluator()
    return evaluator.run_evaluation(dataset_name=dataset_name)


# Script entry point
if __name__ == "__main__":
    print("Running LangSmith evaluation...")
    results = run_evaluation()
    print(f"Evaluation complete. Results: {results}")
