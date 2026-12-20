################################################################################

import pytest
import asyncio
import inspect
from collections import OrderedDict

def test_heartstone_import():
    """Verify core/identity/heartstone.py no longer has a SyntaxError."""
    try:
        from core.identity.heartstone import AURA_HEARTSTONE
        assert AURA_HEARTSTONE is not None
    except SyntaxError as e:
        pytest.fail(f"core/identity/heartstone.py still has a SyntaxError: {e}")
    except ImportError as e:
        pytest.fail(f"core.identity.heartstone import failed: {e}")

def test_plancache_lru():
    """Verify PlanCache uses OrderedDict and has O(1) LRU behavior."""
    from core.planning.planner import PlanCache, ExecutionPlan
    
    cache = PlanCache(max_size=2)
    p1 = ExecutionPlan("goal 1", [], [])
    p2 = ExecutionPlan("goal 2", [], [])
    p3 = ExecutionPlan("goal 3", [], [])
    
    cache.put("h1", p1)
    cache.put("h2", p2)
    
    # Access h1 to move it to end
    cache.get("h1")
    
    # Add p3, should evict p2 (h2) because h1 was used more recently
    cache.put("h3", p3)
    
    assert "h1" in cache.cache
    assert "h3" in cache.cache
    assert "h2" not in cache.cache
    assert len(cache.cache) == 2

def test_ws_manager_async_disconnect():
    """Verify WebSocketManager.disconnect is now async."""
    from interface.server import WebSocketManager
    assert inspect.iscoroutinefunction(WebSocketManager.disconnect)

def test_config_property_introspection():
    """Verify paths are correctly defined (replacement for _get_all_fields test)."""
    from core.config import config
    assert config.paths.project_root is not None
    assert config.paths.data_dir is not None

##
