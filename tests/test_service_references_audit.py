from tools.audit_dead_organs import SourceReferences


def test_static_scan_finds_multiline_and_alias_receivers_without_counting_presence_or_echoes():
    index = SourceReferences()
    index.read("core/example.py", """
from core.container import ServiceContainer as Services
from core.runtime.service_registry import get_runtime_service as find
get_runtime_service = find
services_available = has_runtime_service("registered_only")
instance = Services.peek(
    "cached",
    default=None,
)
meaning = find(service_name="semantic")
same = self.container.get(name="configured")
another = find(variable)
container.register("registrations_do_not_count", factory)
unrelated.get("ordinary_dictionary_key")
text = 'ServiceContainer.get("only_text")'
callback = instance.sample_activations
""", count_methods=True)
    assert set(index.keyed_reads) == {"cached", "semantic", "configured"}
    assert set(index.presence_checks) == {"registered_only"}
    assert index.dynamic_lookup_files == {"core/example.py"}
    assert index.method_references["sample_activations"] == {"core/example.py"}
    index.read("core/bad.py", "broken(", count_methods=False)
    assert index.unparsed_files == {"core/bad.py"}
