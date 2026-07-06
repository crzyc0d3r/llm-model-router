from router.config import load_config
from router.pricing import cheapest_first

CONFIG = load_config("config.yaml")


def test_cheapest_first_orders_gpt4o_mini_before_gpt4o():
    ordered = cheapest_first(CONFIG, CONFIG.cost_aware_candidates)
    assert ordered[0] == "gpt-4o-mini"
    assert "gpt-4o" in ordered
