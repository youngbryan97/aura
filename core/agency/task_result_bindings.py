"""Typed values passed between verified steps of a native task plan."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, NewType

from pydantic import BaseModel, ConfigDict, TypeAdapter

AttributedSourceText = NewType("AttributedSourceText", str)
#: A line of text a skill gave under a name of its own. Whose words they are is not known, so it can be what is looked up
#: or read, and never what is done.
NamedText = NewType("NamedText", str)


class ObservedFileText(BaseModel):
    """A complete text observation from a governed file read."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    path: str
    text: str


def observed_file_text(result: Any) -> ObservedFileText:
    """Remove display line numbers only from a complete file reading."""
    if (not isinstance(result, Mapping) or result.get("ok") is not True or result.get("verification") != "observed"
            or result.get("truncated") is not False or "lines" in result):
        raise ValueError("a complete file reading is required")
    content, path = result.get("content"), result.get("path")
    if not isinstance(content, str) or not isinstance(path, str) or not path:
        raise ValueError("the file reading has no observed path or text")
    lines = content.split("\n")
    decoded = []
    for number, line in enumerate(lines, start=1):
        if not line and number == len(lines):
            decoded.append("")
            break
        prefix = f"{number:04d}: "
        if not line.startswith(prefix):
            raise ValueError("the file reading's line sequence is incomplete")
        decoded.append(line[len(prefix):])
    return ObservedFileText(path=path, text="\n".join(decoded))


@dataclass(frozen=True, slots=True)
class ResultBinding:
    source_step: str
    output: str
    #: The words the output is put in, at {}: "when {} died". The output by itself where empty.
    put_in: str = ""

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) and value for value in (self.source_step, self.output)):
            raise ValueError("a result binding needs a step and a declared output")
        if self.put_in and "{}" not in self.put_in:
            raise ValueError("the words an output is put in need a place for it")

    def said_with(self, value: Any) -> Any:
        """``value`` as the input is to have it."""
        return self.put_in.replace("{}", str(value)) if self.put_in else value


@dataclass(frozen=True, slots=True)
class ResultTransform:
    """An operation whose operands are results from earlier steps."""

    predicate: str
    input_field: str
    description: str
    contract_version: str = "1"
    peer_field: str | None = None
    # Only this named projection may be derived on the way to a requested result.
    derived_output: str = ""

    @property
    def input_fields(self) -> tuple[str, ...]:
        return (self.input_field, self.peer_field) if self.peer_field else (self.input_field,)

    def identity(self, adapter: Callable[..., Any]) -> str:
        argument = adapter.result_input_types[self.input_field]
        identity = (
            getattr(adapter, "__module__", ""), getattr(adapter, "__qualname__", ""),
            self.predicate, self.input_field, self.contract_version,
            getattr(argument, "__module__", ""), getattr(argument, "__qualname__", str(argument)),
            TypeAdapter(argument).json_schema(),
        )
        if self.peer_field:
            peer = adapter.result_input_types[self.peer_field]
            identity += (self.peer_field, getattr(peer, "__module__", ""),
                         getattr(peer, "__qualname__", str(peer)), TypeAdapter(peer).json_schema())
        return _digest(identity)


@dataclass(frozen=True, slots=True)
class ResultPort:
    """A producer's projection from its own result contract."""

    annotation: Any
    observe: Callable[[Any], Any]
    contract_version: str = "1"

    def identity(self) -> str:
        """Include the nominal type and the producer's versioned projection."""
        annotation = self.annotation
        nominal = (
            getattr(annotation, "__module__", ""),
            getattr(annotation, "__qualname__", str(annotation)),
        )
        projection = (
            getattr(self.observe, "__module__", ""),
            getattr(self.observe, "__qualname__", type(self.observe).__qualname__),
        )
        schema = TypeAdapter(annotation).json_schema()
        return _digest((nominal, projection, self.contract_version, schema))

    def capture(self, result: Any, *, max_bytes: int) -> Any:
        adapter = TypeAdapter(self.annotation)
        value = adapter.validate_python(self.observe(result), strict=True)
        durable = adapter.dump_python(value, mode="json", warnings="error")
        encoded = json.dumps(durable, ensure_ascii=False, allow_nan=False).encode()
        if len(encoded) > max_bytes:
            raise ValueError("the observed output exceeds the retained result budget")
        # The value must survive the same serialization used for plan recovery.
        adapter.validate_json(encoded, strict=True)
        return durable

    def restore(self, value: Any) -> Any:
        return TypeAdapter(self.annotation).validate_json(
            json.dumps(value, ensure_ascii=False, allow_nan=False), strict=True,
        )


@dataclass(frozen=True, slots=True)
class TheOneCalled:
    """What a result gives under ``name``, at its top or in each of a list of things in it, where all of it is one text."""

    name: str

    def __call__(self, result: Any) -> str:
        if not isinstance(result, Mapping) or result.get("ok", result.get("success")) is not True:
            raise ValueError("the step did not give a result that did what it was asked")
        held = [result[self.name]] if result.get(self.name) not in (None, "") else [
            row[self.name] for rows in result.values() if isinstance(rows, (list, tuple))
            for row in rows if isinstance(row, Mapping) and row.get(self.name) not in (None, "")]
        texts = {value for value in held if isinstance(value, str)}
        if len(texts) != 1 or len(texts) != len(set(map(str, held))):
            raise ValueError(f"the result gives {len(set(map(str, held)))} things as {self.name.replace('_', ' ')}, and one is needed")
        return texts.pop()


#: What a search that was asked who gives a later step: the one name its pages agree on. What it was asked follows.
WHO_IT_WAS = "who_it_was:"


@dataclass(frozen=True, slots=True)
class WhoItWas:
    asked: str

    def __call__(self, result: Any) -> str:
        from core.search.who_it_was import who_the_pages_say

        return who_the_pages_say(self.asked, result)


def named_port(name: str) -> ResultPort:
    if name.startswith(WHO_IT_WAS):
        return ResultPort(NamedText, WhoItWas(name.removeprefix(WHO_IT_WAS)), contract_version=f"named:{name}")
    return ResultPort(NamedText, TheOneCalled(name), contract_version=f"named:{name}")


def _registered_scalar(registration: Any, name: str, *, result: bool) -> Any:
    from core.cognition.invoking_herself import form_of, result_form_of

    if registration is None:
        return None
    form = result_form_of(registration) if result else form_of(registration)
    field = form.model_fields.get(name) if form is not None else None
    annotation = field.annotation if field is not None else None
    return annotation if annotation in (bool, int, float) else None


@dataclass(frozen=True, slots=True)
class ObservedScalar:
    name: str
    annotation: type

    def __call__(self, result: Any) -> Any:
        if not isinstance(result, Mapping) or result.get("ok", result.get("success")) is not True:
            raise ValueError("the earlier step did not return a successful result")
        value = result.get(self.name)
        if type(value) is not self.annotation or result.get(f"{self.name}_truncated"):
            raise ValueError("the declared output was unavailable or had the wrong type")
        return value


def registered_result_port(registration: Any, name: str) -> ResultPort:
    """Capture a declared scalar exactly, preserving the named text path."""
    annotation = _registered_scalar(registration, name, result=True)
    if annotation is None:
        return named_port(name)
    return ResultPort(annotation, ObservedScalar(name, annotation), contract_version=f"declared-scalar:{name}")


def registered_result_input(registration: Any, name: str) -> Any:
    """Use an explicit scalar input type, or the existing named-text contract."""
    return _registered_scalar(registration, name, result=False) or NamedText


def port_among(ports: Mapping[str, ResultPort], name: str) -> ResultPort | None:
    """The port called ``name`` of those a local executor declares. One that gives what its sources say can also be asked who
    they say it was."""
    return named_port(name) if name.startswith(WHO_IT_WAS) and "source_text" in ports else ports.get(name)


def unique_result_binding(
    annotation: Any, sources: Iterable[tuple[str, Mapping[str, ResultPort]]],
) -> ResultBinding | None:
    """Connect a requested input to its single compatible declared dependency output."""
    compatible = {
        ResultBinding(step_id, name)
        for step_id, ports in sources
        for name, port in ports.items()
        if isinstance(port, ResultPort) and port.annotation == annotation
    }
    return next(iter(compatible)) if len(compatible) == 1 else None


def _digest(body: Any) -> str:
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def output_digest(
    plan_id: str, step_id: str, tool: str, attempt: int,
    *, arguments: Mapping[str, Any], inputs: Mapping[str, ResultBinding], parents: Mapping[str, str],
    outputs: Mapping[str, Any], ports: Mapping[str, str],
) -> str:
    bindings = {key: (binding.source_step, binding.output, *([binding.put_in] if binding.put_in else []))
                for key, binding in inputs.items()}
    return _digest(("aura.task_output.v3", plan_id, step_id, tool, attempt, arguments, bindings, parents, outputs, ports))


def search_source_text(result: Any) -> AttributedSourceText:
    """Retain the attributable readings supplied by the search capability."""
    if not isinstance(result, Mapping) or result.get("ok") is not True:
        raise ValueError("the search did not return a successful source reading")
    sources = result.get("sources")
    if not isinstance(sources, (tuple, list)):
        raise ValueError("the search returned no source list")
    material = []
    for row in sources:
        if not isinstance(row, Mapping):
            continue
        address = row.get("url") or row.get("source")
        words = row.get("text") or row.get("snippet")
        if isinstance(address, str) and address.strip() and isinstance(words, str) and words.strip():
            material.append(f"{address.strip()}\n{words.strip()}")
    if not material:
        raise ValueError("the search returned no attributable text")
    return AttributedSourceText("\n\n".join(material))



def local_corpus_source_text(result: Any) -> AttributedSourceText:
    """Project a locally observed passage with its durable corpus identity."""
    if (not isinstance(result, Mapping) or result.get("success") is not True
            or result.get("provenance") != "local_corpus"):
        raise ValueError("the local corpus did not return a successful source reading")
    results = result.get("results")
    if not isinstance(results, (tuple, list)) or not results:
        raise ValueError("the local corpus returned no observed passages")
    material = []
    for row in results:
        if not isinstance(row, Mapping) or row.get("provenance") != "local_corpus":
            raise ValueError("a passage has no local corpus provenance")
        doc_id, digest = row.get("doc_id"), row.get("document_digest")
        title, source, text = row.get("title"), row.get("source"), row.get("snippet")
        if (type(doc_id) is not int or doc_id <= 0 or not isinstance(digest, str)
                or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
                or not all(isinstance(value, str) and value.strip() for value in (title, source, text))):
            raise ValueError("a local passage has no complete document witness")
        material.append(f"{title.strip()} ({source.strip()})\nlocal_corpus:{doc_id} sha256:{digest}\n{text.strip()}")
    return AttributedSourceText("\n\n".join(material))


def checked_floor_source_text(result: Any) -> AttributedSourceText:
    """Carry an established proof summary with the digest of its checked receipt."""
    if not isinstance(result, Mapping) or result.get("ok") is not True or result.get("verified") is not True:
        raise ValueError("the Floor problem did not reach a checked result")
    if (receipt := result.get("computation_receipt")) is not None:
        from core.runtime.chat_delivery_journal import canonical_request_hash

        if not isinstance(receipt, Mapping):
            raise ValueError("the specialist receipt is invalid")
        body = dict(receipt)
        digest = body.pop("receipt_sha256", None)
        if body.get("schema") == "aura.floor_analysis.v1":
            from core.cognition.floor_problem import _digest

            summary = result.get("summary")
            if (digest != result.get("proof_sha256") or digest != _digest(body)
                    or body.get("status") not in {"proved", "refuted"} or not isinstance(summary, str) or not summary.strip()):
                raise ValueError("the Floor receipt does not establish a result")
            return AttributedSourceText(f"Floor proof sha256:{digest}\n{summary}")
        if (body.get("schema") != "aura.native_problem_result.v1" or body.get("status") != "checked"
                or body.get("complete") is not True or digest != canonical_request_hash(body)
                or not all(isinstance(body.get(field), str) and body[field]
                           for field in ("asked", "answer", "method"))):
            raise ValueError("the specialist receipt does not establish a result")
        asked = body["asked"]
        summary = f"{asked[:1].upper()}{asked[1:]} yielded {body['answer']}. {body['method']}"
        return AttributedSourceText(f"Specialist finding sha256:{digest}\n{summary}")
    summary, digest = result.get("summary"), result.get("proof_sha256")
    if not isinstance(summary, str) or not summary.strip() or not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("the Floor result needs its observed summary and receipt identity")
    return AttributedSourceText(f"Floor proof sha256:{digest}\n{summary}")
