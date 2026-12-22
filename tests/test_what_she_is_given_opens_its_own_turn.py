"""What she is given to go on is inside a turn, whether or not anything comes before it.

LIVE 21 December 2026 the first question of every conversation reached her with her live state outside any turn: her chat sends no
system message, and the resident 27B's template writes the marker that opens a tool result's turn only after looking at the
message before it. This is that part of the template, and one that has no such rule.
"""
from __future__ import annotations

import jinja2
import pytest

from core.brain.llm.chat_format import render_chat_template
from core.utils.injected_blocks import RUNTIME_EVIDENCE_ROLE

pytestmark = pytest.mark.unit

LOOKS_BEHIND = (
    "{%- if messages[0].role == 'system' and messages[0].content %}<|im_start|>system\n{{ messages[0].content }}<|im_end|>\n"
    "{% endif %}{%- for message in messages %}{%- if message.role == 'tool' %}"
    "{%- if loop.previtem and loop.previtem.role != 'tool' %}{{- '<|im_start|>user' }}{%- endif %}"
    "{{- '\n<tool_response>\n' + message.content + '\n</tool_response>' }}"
    "{%- if loop.last or loop.nextitem.role != 'tool' %}{{- '<|im_end|>\n' }}{%- endif %}"
    "{%- elif message.role != 'system' %}{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}"
    "{%- endif %}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}"
)
OPENS_EVERY_ONE = (
    "{%- for message in messages %}{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}"
)


#: As the 27B's own template does where nothing says how hard to think.
SAYS_SOMETHING_FIRST = (
    "{%- if not (messages[0].role == 'system' and messages[0].content) %}{{- '<|im_start|>system\nThink.<|im_end|>\n' }}{%- endif %}"
    + LOOKS_BEHIND)


class _Tokenizer:
    bos_token = None

    def __init__(self, template: str) -> None:
        self.chat_template = template

    def apply_chat_template(self, messages, *, tools=None, add_generation_prompt=True, tokenize=False, **_rest):
        return jinja2.Environment(trim_blocks=True, lstrip_blocks=True).from_string(self.chat_template).render(
            messages=messages, add_generation_prompt=add_generation_prompt)


GIVEN = {"role": RUNTIME_EVIDENCE_ROLE, "content": "The clock says six."}
ASKED = {"role": "user", "content": "What time is it?"}


@pytest.mark.parametrize("template", [LOOKS_BEHIND, SAYS_SOMETHING_FIRST])
@pytest.mark.parametrize("before", [[], [{"role": "system", "content": "Be exact."}],
                                    [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}]])
def test_every_turn_that_closes_was_opened(before: list[dict[str, str]], template: str) -> None:
    said = render_chat_template(_Tokenizer(template), [*before, GIVEN, ASKED])
    assert said.count("<|im_start|>") == said.count("<|im_end|>") + 1, said
    assert "<|im_start|>user\n<tool_response>\nThe clock says six." in said


def test_a_template_that_opens_every_turn_is_given_nothing_more() -> None:
    said = render_chat_template(_Tokenizer(OPENS_EVERY_ONE), [GIVEN, ASKED])
    assert said.startswith("<|im_start|>tool\nThe clock says six.") and "system" not in said
