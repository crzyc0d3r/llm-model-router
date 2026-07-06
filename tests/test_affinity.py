from router.affinity import InMemoryAffinityStore


def test_pin_is_remembered_until_ttl_expires():
    store = InMemoryAffinityStore()
    assert store.get("session-a") is None
    store.set("session-a", "claude-sonnet-4.5", ttl_seconds=60)
    assert store.get("session-a") == "claude-sonnet-4.5"


def test_pin_expires():
    store = InMemoryAffinityStore()
    store.set("session-b", "gpt-4o-mini", ttl_seconds=0)
    import time
    time.sleep(0.01)
    assert store.get("session-b") is None
