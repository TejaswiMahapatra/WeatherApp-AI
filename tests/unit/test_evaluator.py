"""Unit tests for LangSmith evaluator.

Tests evaluation logic without requiring actual LangSmith connection.
"""

import pytest
from unittest.mock import patch, MagicMock
import os


class TestSetupLangsmithTracing:
    """Test cases for setup_langsmith_tracing function."""

    @patch("src.evaluation.evaluator.get_settings")
    def test_setup_sets_environment_variables(self, mock_settings):
        """Test that environment variables are set correctly."""
        mock_settings.return_value.langchain_tracing_v2 = True
        mock_settings.return_value.langchain_api_key = "test-key"
        mock_settings.return_value.langchain_project = "test-project"

        from src.evaluation.evaluator import setup_langsmith_tracing
        setup_langsmith_tracing()

        assert os.environ.get("LANGCHAIN_TRACING_V2") == "true"
        assert os.environ.get("LANGCHAIN_API_KEY") == "test-key"
        assert os.environ.get("LANGCHAIN_PROJECT") == "test-project"

    @patch("src.evaluation.evaluator.get_settings")
    def test_setup_handles_none_api_key(self, mock_settings):
        """Test that None API key is converted to empty string."""
        mock_settings.return_value.langchain_tracing_v2 = False
        mock_settings.return_value.langchain_api_key = None
        mock_settings.return_value.langchain_project = "project"

        from src.evaluation.evaluator import setup_langsmith_tracing
        setup_langsmith_tracing()

        assert os.environ.get("LANGCHAIN_API_KEY") == ""


class TestLangSmithEvaluator:
    """Test cases for LangSmithEvaluator class."""

    @patch("src.evaluation.evaluator.Client")
    @patch("src.evaluation.evaluator.setup_langsmith_tracing")
    @patch("src.evaluation.evaluator.get_settings")
    def test_initialization(self, mock_settings, mock_setup, mock_client_class):
        """Test evaluator initialization."""
        mock_settings.return_value.langchain_api_key = "test-key"
        mock_settings.return_value.langchain_project = "test-project"

        from src.evaluation.evaluator import LangSmithEvaluator
        evaluator = LangSmithEvaluator()

        mock_setup.assert_called_once()
        mock_client_class.assert_called_once_with(api_key="test-key")
        assert evaluator._project_name == "test-project"

    @patch("src.evaluation.evaluator.Client")
    @patch("src.evaluation.evaluator.setup_langsmith_tracing")
    @patch("src.evaluation.evaluator.get_settings")
    def test_get_default_test_examples(self, mock_settings, mock_setup, mock_client):
        """Test getting default test examples."""
        mock_settings.return_value.langchain_api_key = "test-key"
        mock_settings.return_value.langchain_project = "test-project"

        from src.evaluation.evaluator import LangSmithEvaluator
        evaluator = LangSmithEvaluator()
        examples = evaluator.get_default_test_examples()

        assert len(examples) == 9  # 3 weather + 4 document + 2 general
        assert any(ex["category"] == "weather" for ex in examples)
        assert any(ex["category"] == "document" for ex in examples)
        assert any(ex["category"] == "general" for ex in examples)

    @patch("src.evaluation.evaluator.Client")
    @patch("src.evaluation.evaluator.setup_langsmith_tracing")
    @patch("src.evaluation.evaluator.get_settings")
    def test_get_default_examples_structure(self, mock_settings, mock_setup, mock_client):
        """Test that default examples have required keys."""
        mock_settings.return_value.langchain_api_key = "test-key"
        mock_settings.return_value.langchain_project = "test-project"

        from src.evaluation.evaluator import LangSmithEvaluator
        evaluator = LangSmithEvaluator()
        examples = evaluator.get_default_test_examples()

        for example in examples:
            assert "input" in example
            assert "output" in example
            assert "category" in example

    @patch("src.evaluation.evaluator.Client")
    @patch("src.evaluation.evaluator.setup_langsmith_tracing")
    @patch("src.evaluation.evaluator.get_settings")
    def test_evaluate_relevance_with_good_response(self, mock_settings, mock_setup, mock_client):
        """Test relevance evaluator with a good response."""
        mock_settings.return_value.langchain_api_key = "test-key"
        mock_settings.return_value.langchain_project = "test-project"

        from src.evaluation.evaluator import LangSmithEvaluator
        evaluator = LangSmithEvaluator()

        mock_run = MagicMock()
        mock_run.outputs = {"output": "This is a detailed response about the weather in London."}
        mock_example = MagicMock()

        result = evaluator.evaluate_relevance(mock_run, mock_example)

        assert result["key"] == "relevance"
        assert result["score"] == 1.0
        assert "relevant" in result["comment"].lower()

    @patch("src.evaluation.evaluator.Client")
    @patch("src.evaluation.evaluator.setup_langsmith_tracing")
    @patch("src.evaluation.evaluator.get_settings")
    def test_evaluate_relevance_with_short_response(self, mock_settings, mock_setup, mock_client):
        """Test relevance evaluator with a too-short response."""
        mock_settings.return_value.langchain_api_key = "test-key"
        mock_settings.return_value.langchain_project = "test-project"

        from src.evaluation.evaluator import LangSmithEvaluator
        evaluator = LangSmithEvaluator()

        mock_run = MagicMock()
        mock_run.outputs = {"output": "Hi"}
        mock_example = MagicMock()

        result = evaluator.evaluate_relevance(mock_run, mock_example)

        assert result["key"] == "relevance"
        assert result["score"] == 0.0
        assert "short" in result["comment"].lower() or "empty" in result["comment"].lower()

    @patch("src.evaluation.evaluator.Client")
    @patch("src.evaluation.evaluator.setup_langsmith_tracing")
    @patch("src.evaluation.evaluator.get_settings")
    def test_evaluate_relevance_with_empty_output(self, mock_settings, mock_setup, mock_client):
        """Test relevance evaluator with empty output."""
        mock_settings.return_value.langchain_api_key = "test-key"
        mock_settings.return_value.langchain_project = "test-project"

        from src.evaluation.evaluator import LangSmithEvaluator
        evaluator = LangSmithEvaluator()

        mock_run = MagicMock()
        mock_run.outputs = None
        mock_example = MagicMock()

        result = evaluator.evaluate_relevance(mock_run, mock_example)

        assert result["score"] == 0.0

    @patch("src.evaluation.evaluator.Client")
    @patch("src.evaluation.evaluator.setup_langsmith_tracing")
    @patch("src.evaluation.evaluator.get_settings")
    def test_evaluate_correctness_full_match(self, mock_settings, mock_setup, mock_client):
        """Test correctness evaluator with full concept match."""
        mock_settings.return_value.langchain_api_key = "test-key"
        mock_settings.return_value.langchain_project = "test-project"

        from src.evaluation.evaluator import LangSmithEvaluator
        evaluator = LangSmithEvaluator()

        mock_run = MagicMock()
        mock_run.outputs = {"output": "Here is the weather information for London today."}
        mock_example = MagicMock()
        mock_example.outputs = {"expected_output": "weather information for London"}

        result = evaluator.evaluate_correctness(mock_run, mock_example)

        assert result["key"] == "correctness"
        assert result["score"] == 1.0
        assert "4/4" in result["comment"]

    @patch("src.evaluation.evaluator.Client")
    @patch("src.evaluation.evaluator.setup_langsmith_tracing")
    @patch("src.evaluation.evaluator.get_settings")
    def test_evaluate_correctness_partial_match(self, mock_settings, mock_setup, mock_client):
        """Test correctness evaluator with partial concept match."""
        mock_settings.return_value.langchain_api_key = "test-key"
        mock_settings.return_value.langchain_project = "test-project"

        from src.evaluation.evaluator import LangSmithEvaluator
        evaluator = LangSmithEvaluator()

        mock_run = MagicMock()
        mock_run.outputs = {"output": "The weather is sunny."}
        mock_example = MagicMock()
        mock_example.outputs = {"expected_output": "weather information for London"}

        result = evaluator.evaluate_correctness(mock_run, mock_example)

        assert result["key"] == "correctness"
        assert 0 < result["score"] < 1.0

    @patch("src.evaluation.evaluator.Client")
    @patch("src.evaluation.evaluator.setup_langsmith_tracing")
    @patch("src.evaluation.evaluator.get_settings")
    def test_evaluate_correctness_no_match(self, mock_settings, mock_setup, mock_client):
        """Test correctness evaluator with no concept match."""
        mock_settings.return_value.langchain_api_key = "test-key"
        mock_settings.return_value.langchain_project = "test-project"

        from src.evaluation.evaluator import LangSmithEvaluator
        evaluator = LangSmithEvaluator()

        mock_run = MagicMock()
        mock_run.outputs = {"output": "Hello there!"}
        mock_example = MagicMock()
        mock_example.outputs = {"expected_output": "xyz abc def ghi"}

        result = evaluator.evaluate_correctness(mock_run, mock_example)

        assert result["key"] == "correctness"
        assert result["score"] == 0.0

    @patch("src.evaluation.evaluator.Client")
    @patch("src.evaluation.evaluator.setup_langsmith_tracing")
    @patch("src.evaluation.evaluator.get_settings")
    def test_evaluate_correctness_empty_expected(self, mock_settings, mock_setup, mock_client):
        """Test correctness evaluator with empty expected output."""
        mock_settings.return_value.langchain_api_key = "test-key"
        mock_settings.return_value.langchain_project = "test-project"

        from src.evaluation.evaluator import LangSmithEvaluator
        evaluator = LangSmithEvaluator()

        mock_run = MagicMock()
        mock_run.outputs = {"output": "Some response"}
        mock_example = MagicMock()
        mock_example.outputs = None

        result = evaluator.evaluate_correctness(mock_run, mock_example)

        assert result["key"] == "correctness"
        assert result["score"] == 0.0

    @patch("src.evaluation.evaluator.Client")
    @patch("src.evaluation.evaluator.setup_langsmith_tracing")
    @patch("src.evaluation.evaluator.get_settings")
    def test_create_dataset(self, mock_settings, mock_setup, mock_client_class):
        """Test dataset creation."""
        mock_settings.return_value.langchain_api_key = "test-key"
        mock_settings.return_value.langchain_project = "test-project"

        mock_client = MagicMock()
        mock_dataset = MagicMock()
        mock_dataset.id = "dataset-123"
        mock_client.create_dataset.return_value = mock_dataset
        mock_client_class.return_value = mock_client

        from src.evaluation.evaluator import LangSmithEvaluator
        evaluator = LangSmithEvaluator()

        examples = [
            {"input": "Query 1", "output": "Expected 1"},
            {"input": "Query 2", "output": "Expected 2"},
        ]
        result = evaluator.create_dataset("test-dataset", examples, "Test description")

        assert result == "dataset-123"
        mock_client.create_dataset.assert_called_once()
        assert mock_client.create_example.call_count == 2

    @patch("src.evaluation.evaluator.Client")
    @patch("src.evaluation.evaluator.setup_langsmith_tracing")
    @patch("src.evaluation.evaluator.get_settings")
    def test_create_dataset_without_description(self, mock_settings, mock_setup, mock_client_class):
        """Test dataset creation with default description."""
        mock_settings.return_value.langchain_api_key = "test-key"
        mock_settings.return_value.langchain_project = "test-project"

        mock_client = MagicMock()
        mock_dataset = MagicMock()
        mock_dataset.id = "dataset-456"
        mock_client.create_dataset.return_value = mock_dataset
        mock_client_class.return_value = mock_client

        from src.evaluation.evaluator import LangSmithEvaluator
        evaluator = LangSmithEvaluator()

        examples = [{"input": "Test", "output": "Response"}]
        result = evaluator.create_dataset("my-dataset", examples)

        assert result == "dataset-456"
        call_kwargs = mock_client.create_dataset.call_args[1]
        assert "test-project" in call_kwargs["description"]

    @patch("src.evaluation.evaluator.WeatherRAGAgent")
    @patch("src.evaluation.evaluator.Client")
    @patch("src.evaluation.evaluator.setup_langsmith_tracing")
    @patch("src.evaluation.evaluator.get_settings")
    def test_run_agent_for_evaluation(self, mock_settings, mock_setup, mock_client, mock_agent_class):
        """Test running agent for evaluation."""
        mock_settings.return_value.langchain_api_key = "test-key"
        mock_settings.return_value.langchain_project = "test-project"

        mock_agent = MagicMock()
        mock_agent.query.return_value = "Agent response"
        mock_agent_class.return_value = mock_agent

        from src.evaluation.evaluator import LangSmithEvaluator
        evaluator = LangSmithEvaluator()

        result = evaluator.run_agent_for_evaluation({"query": "What is the weather?"})

        assert result == {"output": "Agent response"}
        mock_agent.query.assert_called_once_with("What is the weather?")


class TestRunEvaluationFunction:
    """Test cases for the run_evaluation convenience function."""

    @patch("src.evaluation.evaluator.LangSmithEvaluator")
    def test_run_evaluation_creates_evaluator(self, mock_evaluator_class):
        """Test that run_evaluation creates evaluator instance."""
        mock_evaluator = MagicMock()
        mock_evaluator.run_evaluation.return_value = {"results": "success"}
        mock_evaluator_class.return_value = mock_evaluator

        from src.evaluation.evaluator import run_evaluation
        result = run_evaluation("test-dataset")

        mock_evaluator_class.assert_called_once()
        mock_evaluator.run_evaluation.assert_called_once_with(dataset_name="test-dataset")
        assert result == {"results": "success"}

    @patch("src.evaluation.evaluator.LangSmithEvaluator")
    def test_run_evaluation_without_dataset_name(self, mock_evaluator_class):
        """Test run_evaluation with None dataset name."""
        mock_evaluator = MagicMock()
        mock_evaluator.run_evaluation.return_value = {"results": "success"}
        mock_evaluator_class.return_value = mock_evaluator

        from src.evaluation.evaluator import run_evaluation
        result = run_evaluation()

        mock_evaluator.run_evaluation.assert_called_once_with(dataset_name=None)
