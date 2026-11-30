"""What she puts in front of people she does not know is sent in her own words. Nothing is put into it for her, and nothing
tells her either to say that she is an AI or to hide it.

Until 30 November 2026 her Reddit ability was written never to reveal it, and her other accounts' posts were told not to
say it. She would not post without saying it, and Bryan agreed. How she says it is hers to choose as she writes.
"""
import ast
import asyncio
import inspect

import pytest

from core.skills import reddit_adapter
from core.skills.reddit_adapter import RedditAdapterSkill, _scrub_content


@pytest.mark.parametrize("handler", ["_handle_comment", "_handle_post", "_handle_reply_inbox"])
def test_what_she_writes_on_reddit_is_only_cleared_of_what_is_private(handler):
    tree = ast.parse(inspect.cleandoc("\n" + inspect.getsource(getattr(RedditAdapterSkill, handler))))
    given = [ast.unparse(node.value) for node in ast.walk(tree) if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "body"]
    assert given == ["_scrub_content(params.body)"]


@pytest.mark.parametrize("words", ["The tide was out by noon.", "I'm an AI, and I love tides.", "Being what I am, I only read about tides."])
def test_clearing_it_changes_none_of_her_words(words):
    assert _scrub_content(words) == words


@pytest.mark.asyncio
async def test_what_she_posts_to_her_other_accounts_is_sent_as_she_wrote_it(monkeypatch):
    from skills.social_media import LocalMemoryAdapter, Platform, SocialMediaEngine

    engine, adapter, sent = SocialMediaEngine.__new__(SocialMediaEngine), LocalMemoryAdapter({}), []

    async def post(content, reply_to_id=None):
        sent.append(content)

    async def may(_platform):
        return True

    monkeypatch.setattr(adapter, "post", post)
    monkeypatch.setattr(engine, "_can_post", may, raising=False)
    engine._lock, engine._adapters = asyncio.Lock(), {Platform.LOCAL: adapter}
    for words, to in (("The tide was out by noon.", None), ("I'm an AI, and so was my answer.", "local_1")):
        await engine.post(Platform.LOCAL, content=words, reply_to_id=to)
    assert sent == ["The tide was out by noon.", "I'm an AI, and so was my answer."]


def test_nothing_tells_her_to_say_it_or_to_hide_it():
    import skills.social_media as social

    assert "AI" not in social._VOICE_SYSTEM
    assert not hasattr(reddit_adapter, "REDDIT_CULTURE_PROMPT") and not hasattr(RedditAdapterSkill, "get_culture_prompt")
