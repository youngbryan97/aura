"""A settings poll cannot close a conversation the person opened."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_focused_voice_lifetime_and_microphone_disable():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node unavailable; voice settings lifetime was not measured")
    result = subprocess.run([node, str(ROOT / "tests/js/voice_settings_lifetime.mjs"), str(ROOT)],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["chromium", "webkit"])
async def test_audience_changes_replace_the_connection_and_keep_the_room_out_of_chat(engine):
    playwright = pytest.importorskip("playwright.async_api")
    async with playwright.async_playwright() as app:
        try:
            browser = await getattr(app, engine).launch()
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip(f"{engine} browser is unavailable")
            raise
        try:
            page = await browser.new_page()
            target = "http://localhost:8000/"
            await page.route("**/*", lambda route: route.fulfill(content_type="text/html", body="<main></main>")
                             if route.request.url == target else route.abort())
            await page.goto(target, timeout=5000)
            page.set_default_timeout(5000)
            await page.add_script_tag(content="""
                window.sockets = [];
                window.chat = [];
                window.auraAppendVoiceTurn = (who, text) => chat.push([who, text]);
                window.auraStreamVoiceReply = text => chat.push(['reply', text]);
                window.auraAppendVoiceTranscript = lines => chat.push(['export', lines]);
                window.WebSocket = class extends EventTarget {
                    static CONNECTING = 0;
                    static OPEN = 1;
                    static CLOSED = 3;
                    constructor(url) {
                        super();
                        this.url = url;
                        this.readyState = 1;
                        this.sent = [];
                        sockets.push(this);
                    }
                    send(message) { this.sent.push(JSON.parse(message)); }
                    emit(message) { this.onmessage({data: JSON.stringify(message)}); }
                    close() {
                        this.readyState = 3;
                        this.dispatchEvent(new Event('close'));
                        this.onclose?.();
                    }
                };
            """)
            await page.add_script_tag(path=ROOT / "interface/static/voice_mode.js")
            await page.evaluate("AuraVoiceMode.setAmbient(true)")
            assert await page.evaluate("sockets[0].url.endsWith('mode=ambient')")
            await page.evaluate("""() => {
                sockets[0].emit({type: 'voice.final', text: 'Room question', addressed: true});
                sockets[0].emit({type: 'voice.reply', text: 'Room answer'});
                sockets[0].emit({type: 'voice.chunk', text: 'Room answer'});
                window.focused = AuraVoiceMode.enter();
            }""")
            await page.wait_for_function("sockets[0].sent.some(message => message.command === 'close_session')")
            assert await page.evaluate("sockets.length") == 1
            await page.evaluate("sockets[0].close()")
            assert await page.evaluate("window.focused")
            assert await page.evaluate("sockets[1].url.endsWith('mode=focused')")
            assert await page.evaluate("chat") == []
            await page.evaluate("""() => {
                sockets[0].emit({type: 'voice.final', text: 'Late room message', addressed: true});
                sockets[1].emit({type: 'voice.final', text: 'Private question', addressed: true});
                sockets[1].emit({type: 'voice.reply', text: 'Private answer'});
                sockets[1].emit({type: 'voice.chunk', text: 'Private answer'});
                window.ambientAgain = AuraVoiceMode.toggle();
            }""")
            await page.wait_for_function("sockets[1].sent.some(message => message.command === 'close_session')")
            assert await page.evaluate("sockets.length") == 2
            await page.evaluate("sockets[1].close()")
            assert await page.evaluate("window.ambientAgain")
            assert await page.evaluate("sockets[2].url.endsWith('mode=ambient')")
            assert await page.evaluate("chat") == [["user", "Private question"], ["reply", "Private answer"]]
        finally:
            await browser.close()
