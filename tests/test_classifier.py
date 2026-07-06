from router.classifier import classify
from router.config import load_config

CONFIG = load_config("config.yaml")


def test_code_generation_routes_to_claude():
    pref = classify(
        "implement a rate limiter middleware for a FastAPI app using Redis",
        CONFIG.routing_preferences,
    )
    assert pref.model == "claude-sonnet-4.5"


def test_conceptual_question_routes_to_gpt4o_mini():
    pref = classify(
        "what does the __init__ method do in Python?",
        CONFIG.routing_preferences,
    )
    assert pref.model == "gpt-4o-mini"


def test_unmatched_prompt_falls_back_to_general_tasks():
    pref = classify("asdlkfj qwerty zzz", CONFIG.routing_preferences)
    assert pref.name == "general_tasks"
