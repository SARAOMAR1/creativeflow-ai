import pytest

from agents.prompt_agent import validate_refinement_input


def test_empty_feedback_is_rejected():
    with pytest.raises(ValueError, match="Describe what you want to change"):
        validate_refinement_input("a professional product photo", "   ")


def test_missing_prompt_is_rejected():
    with pytest.raises(ValueError, match="Build a prompt first"):
        validate_refinement_input("   ", "make the lighting warmer")


def test_valid_refinement_request_is_accepted():
    validate_refinement_input("a professional product photo", "make the lighting warmer")
