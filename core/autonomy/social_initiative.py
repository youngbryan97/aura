"""The initiatives that involve somebody else.

Mail and forum reading, and what she does about them. Reading is cheap and
answering is not, so the classification is separate from the draft and the
draft is separate from sending: an initiative that decides to reply still has
to pass the same authority gate any other outward action does.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any

from core.runtime.service_access import (
    optional_service,
)
from core.runtime.tool_result_contracts import tool_result_is_deferred


class _StartsSomethingSocial:
    """Lifted whole from AutonomousInitiativeLoop; see autonomous_initiative_loop.py."""

    async def _execute_email_adapter(
        self, payload: dict[str, Any], cap_engine: Any = None
    ) -> dict[str, Any]:
        cap_engine = cap_engine or optional_service("capability_engine", default=None)
        if cap_engine is not None and hasattr(cap_engine, "execute"):
            # A reply she wrote goes out under its own origin, the one Bryan's standing yes to her replies names
            # (core/executive/standing_authority.py, aura.own-mail-replies); sent as a read of her inbox, it was
            # refused every round.
            from core.executive.standing_authority import MAIL_REPLY_ORIGIN

            replying = str(payload.get("mode") or "") == "reply"
            origin = MAIL_REPLY_ORIGIN if replying else "autonomous_initiative_loop"
            return await cap_engine.execute(
                "email_adapter",
                payload,
                {
                    "origin": origin,
                    "intent_source": origin,
                    "objective": ("Send her reply to the person whose message it answers." if replying
                                  else "Read connected email state for bounded autonomous triage."),
                    "user_facing": False,
                },
            )

        from core.skills.email_adapter import EmailAdapterSkill, EmailInput

        skill = EmailAdapterSkill()
        return await skill.safe_execute(EmailInput(**payload), {})

    async def _execute_reddit_adapter(
        self, payload: dict[str, Any], cap_engine: Any = None
    ) -> dict[str, Any]:
        cap_engine = cap_engine or optional_service("capability_engine", default=None)
        if cap_engine is not None and hasattr(cap_engine, "execute"):
            return await cap_engine.execute(
                "reddit_adapter",
                payload,
                {
                    "origin": "autonomous_initiative_loop",
                    "intent_source": "autonomous_initiative_loop",
                    "objective": "Read connected Reddit state for bounded autonomous social awareness.",
                    "user_facing": False,
                },
            )

        from core.skills.reddit_adapter import RedditAdapterSkill, RedditInput

        skill = RedditAdapterSkill()
        return await skill.safe_execute(
            RedditInput(**payload),
            {
                "origin": "autonomous_initiative_loop",
                "intent_source": "autonomous_initiative_loop",
                "objective": (
                    "Read public Reddit state for bounded autonomous social awareness."
                ),
                "user_facing": False,
            },
        )

    def _source_kind_note(self, url: str) -> dict[str, Any]:
        """What kind of source this is, for material with no single claim."""
        try:
            from core.knowledge.source_comprehension import classify_source

            kind, caveat = classify_source(url)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
            return {}
        return {"source_kind": kind, "source_caveat": caveat} if caveat else {}

    async def _remember_social_observation(
        self,
        text: str,
        *,
        tags: list[str] | None = None,
        importance: float = 0.45,
        comprehension: dict[str, Any] | None = None,
    ) -> None:
        # Imported here rather than at module level: the module these
        # came from imports this one to build the class. A call-time
        # import also still sees a test's patch of the original.
        from .autonomous_initiative_loop import (
            _record_initiative_degradation,
            logger,
        )

        text = " ".join(str(text or "").strip().split())
        if not text:
            return
        try:
            memory = optional_service("memory_manager", default=None)
            if memory and hasattr(memory, "store"):
                store_kwargs: dict[str, Any] = {
                    "importance": importance,
                    "tags": tags or ["autonomy", "social"],
                }
                if comprehension:
                    # Kept BESIDE the sentence, so a later reader can see the
                    # claim, the source's kind, and where it landed against
                    # what she holds — not just that a page went by.
                    store_kwargs["metadata"] = {"comprehension": comprehension}
                try:
                    await memory.store(text[:1800], **store_kwargs)
                except TypeError:
                    # An older store() without metadata support still gets the
                    # comprehended sentence, which is the important half.
                    await memory.store(
                        text[:1800],
                        importance=importance,
                        tags=tags or ["autonomy", "social"],
                    )
        except (RuntimeError, AttributeError, TypeError) as exc:
            _record_initiative_degradation(
                exc,
                action="kept social observation transient after memory write failed",
                severity="warning",
                extra={"tags": tags or ["autonomy", "social"], "importance": importance},
            )
            logger.debug("Social observation memory write failed: %s", exc)

    def _social_due_actions(self, now: float) -> dict[str, bool]:
        return {
            "email": now - float(self._last_email_check or 0.0) > 900.0,
            "reddit": now - float(self._last_reddit_check or 0.0) > 2700.0,
        }

    @staticmethod
    def _email_preview(body: str, *, limit: int = 240) -> str:
        clean = " ".join(str(body or "").replace("\r", "\n").split())
        return clean[:limit].strip()

    @staticmethod
    def _classify_email_message(
        message: dict[str, Any], read_result: dict[str, Any]
    ) -> dict[str, Any]:
        from .autonomous_initiative_loop import (
            AutonomousInitiativeLoop,
        )

        # Who sent it and how it reached her, read from its headers (core/skills/what_mail_is.py), not from words in
        # its body: a program's mail is not answered; a person's to her is hers to answer; a list's, a copy or a
        # forward is read and not answered.
        sender = str(read_result.get("from") or message.get("from") or "Unknown")
        subject = str(read_result.get("subject") or message.get("subject") or "(no subject)")
        body = str(read_result.get("body") or "")
        automated = str(read_result.get("automated") or message.get("automated") or "")
        addressed = str(read_result.get("addressed") or message.get("addressed") or "")
        from_owner = "youngbryan97" in sender.lower()
        if automated or read_result.get("is_auto_reply"):
            action = "not_answered_automated"
        elif from_owner or addressed == "to":
            action = "hers_to_answer"
        else:
            action = "read_not_answered"
        return {
            "uid": str(read_result.get("uid") or message.get("uid") or ""),
            "from": sender,
            "subject": subject,
            "body": body,
            "message_id": str(read_result.get("message_id") or ""),
            "preview": AutonomousInitiativeLoop._email_preview(body),
            "is_auto_reply": bool(automated or read_result.get("is_auto_reply")),
            "automated": automated,
            "addressed": addressed,
            "from_owner": from_owner,
            "action": action,
        }

    @staticmethod
    async def _draft_email_response(triage: dict[str, Any]) -> str:
        """Her own reply to a person's message (core/skills/her_replies_to_mail.py); '' for any other."""
        if triage.get("action") != "hers_to_answer":
            return ""
        from core.skills.her_replies_to_mail import her_reply_to

        return await her_reply_to(triage)

    async def _social_interaction_loop(self) -> None:
        """Autonomous social presence: check email and Reddit."""
        from .autonomous_initiative_loop import (
            _passive_social_allowed,
            _record_initiative_degradation,
            logger,
        )

        while self.running:
            try:
                if not _passive_social_allowed(self.orchestrator):
                    await asyncio.sleep(60)
                    continue

                now = time.time()

                due = self._social_due_actions(now)

                # Email every 15 minutes, Reddit every 45. A round the
                # capability engine deferred never reached her inbox or Reddit,
                # so it is not counted as one: she tries again the next minute
                # she is let through.
                if due["email"] and not await self._check_email_initiative():
                    self._last_email_check = time.time()

                if due["reddit"] and not await self._check_reddit_initiative():
                    self._last_reddit_check = time.time()

            except asyncio.CancelledError:
                break
            except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                _record_initiative_degradation(
                    e,
                    action="continued social interaction loop after transient adapter failure",
                    severity="warning",
                )
                logger.debug("Social interaction loop error: %s", e)

            await asyncio.sleep(60)

    @staticmethod
    def _why_not(result: dict[str, Any]) -> str:
        """Why a skill call did not do its work. The capability engine refuses, defers and rate-limits with `reason`,
        `status` and `message` rather than `error`; every one of those read "unknown error" in the feed (live,
        2026-09-15, four cards in one tick)."""
        return next((str(result.get(key)) for key in ("error", "message", "reason", "status") if result.get(key)),
                    "no reason given")

    @staticmethod
    def _hers_to_answer(sender: str, addressed: str) -> bool:
        """A message Bryan sent her, or one sent to her address (not a copy, a list or a forward)."""
        return "youngbryan97" in str(sender or "").lower() or addressed == "to"

    @classmethod
    def _mail_in_reading_order(cls, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Her unread, a person's mail to her first, each kind newest first.

        LIVE 10 November 2026: the check lists her unread oldest first and her round read the first three of the five
        newest. Bryan's "Hey!" was the fifth, behind three automated notices, and was never read.
        """
        order = list(enumerate(messages))
        order.sort(key=lambda pair: (
            bool(pair[1].get("automated")) or not cls._hers_to_answer(pair[1].get("from"), pair[1].get("addressed")),
            -pair[0]))
        return [message for _place, message in order]

    async def _send_what_is_hers_to_send(self, cap_engine: Any) -> set[str]:
        """Send each reply she wrote while she may send her own and that has not gone; the ids that went.

        A send can be deferred like any background act, and a deferred one is tried again next round rather than
        lost (core/skills/her_replies_to_mail.to_send). Each outcome is said: the first one was silent.
        """
        from .autonomous_initiative_loop import logger

        from core.skills.her_replies_to_mail import mark_sent, sends_without_asking, to_send

        if not sends_without_asking():
            return set()
        went: set[str] = set()
        for draft in await asyncio.to_thread(to_send):
            sent = await self._execute_email_adapter(
                {"mode": "reply", "uid": draft.get("uid"), "body": draft.get("reply"),
                 "in_reply_to": draft.get("message_id") or None},
                cap_engine=cap_engine,
            )
            if sent.get("ok"):
                await mark_sent(str(draft["id"]))
                went.add(str(draft["id"]))
                # Kept as her chat answers are, where the mail asked about her (core/self/what_she_holds_over_time.py).
                from core.self.what_she_holds_over_time import note_an_answer

                await note_an_answer(str(draft.get("asked") or ""), str(draft.get("reply") or ""),
                                     who=str(draft.get("to") or ""))
                logger.info("Her reply to %s about %r went out (%s).", draft.get("to"), draft.get("subject"), draft["id"])
            elif tool_result_is_deferred(sent):
                logger.info("Her reply %s is kept for her next round, its send deferred: %s", draft["id"], self._why_not(sent))
                break
            else:
                logger.warning("Her reply %s could not be sent: %s", draft["id"], self._why_not(sent))
        return went

    async def _check_email_initiative(self) -> str:
        """Read her unread mail and answer what is hers to answer: why the round was deferred, or "" when it ran."""
        from .autonomous_initiative_loop import (
            _record_initiative_degradation,
            logger,
        )

        from core.skills.email_adapter import EmailAdapterSkill

        # No credentials, no inbox to look at. Called anyway, every fifteen
        # minutes on both day runs the skill ran under an executive token and
        # came back "credentials not found" (34 warnings in two days).
        if not await asyncio.to_thread(EmailAdapterSkill.configured):
            logger.debug("Email not configured; no inbox to check.")
            return ""
        logger.info("Checking email for autonomous initiatives...")
        try:
            cap_engine = optional_service("capability_engine", default=None)
            # Headers only, as many as one check returns (email_adapter._bounded_limit), so who sent each message is
            # known before any body is read.
            result = await self._execute_email_adapter(
                {"mode": "check", "limit": 50}, cap_engine=cap_engine
            )
            if not result.get("ok"):
                # This returned without a word, and the round counted as a check (LIVE 10 November 2026).
                why = self._why_not(result)
                if tool_result_is_deferred(result):
                    logger.info("Her mail round was deferred before it reached her inbox: %s", why)
                    return why
                logger.info("Her mail round could not read her inbox: %s", why)
                return ""

            unread_count = result.get("unread", 0)
            if unread_count > 0:
                self._emit_feed(
                    "Email Update",
                    f"I have {unread_count} unread emails. Scanning for anything urgent.",
                    category="Social",
                )

            from core.skills.her_replies_to_mail import answered, answers, hold_for_bryan, sends_without_asking

            # Replies a deferral kept back go first: each was written to a person who is still waiting.
            await self._send_what_is_hers_to_send(cap_engine)

            # What she has answered already, held or sent, from her drafts: a restart does not forget it.
            already = await asyncio.to_thread(answered)
            triaged: list[dict[str, Any]] = []
            now = time.time()
            for msg in self._mail_in_reading_order(list(result.get("messages") or [])):
                if len(triaged) >= 3:
                    break
                uid = str(msg.get("uid") or "")
                key = answers(msg)
                if not uid or key in already:
                    continue
                # A message read and left is not read again this run; one that was hers to answer and got no reply
                # (her turn found nothing to say, or did not finish) is tried again after half an hour.
                if now - float(self._recent_email_uids.get(key, 0.0) or 0.0) < 1800.0:
                    continue
                self._recent_email_uids[key] = now
                read_result = await self._execute_email_adapter(
                    {"mode": "read", "uid": uid}, cap_engine=cap_engine
                )
                if tool_result_is_deferred(read_result):
                    # Her reply turn holds the foreground for a while after it, and every read behind it was
                    # deferred in turn: each went to her feed as a card and was not tried again for half an hour
                    # (LIVE 10 November 2026). The round ends here and the message waits for the next one.
                    self._recent_email_uids.pop(key, None)
                    logger.info("Her mail round stopped at UID %s, deferred: %s", uid, self._why_not(read_result))
                    break
                if not read_result.get("ok"):
                    self._emit_feed(
                        "Email Triage",
                        f"Could not read UID {uid}: {self._why_not(read_result)}",
                        category="Social",
                    )
                    continue
                triage = self._classify_email_message(msg, read_result)
                triage["draft_reply"] = await self._draft_email_response(triage)
                if triage["draft_reply"]:
                    triage["draft_id"] = await hold_for_bryan(triage, triage["draft_reply"])
                    if sends_without_asking():
                        triage["sent"] = triage["draft_id"] in await self._send_what_is_hers_to_send(cap_engine)
                if triage["action"] != "hers_to_answer" or triage["draft_reply"]:
                    self._recent_email_uids[key] = float("inf")
                triaged.append(triage)

                action_label = str(triage.get("action") or "watch")
                preview = str(triage.get("preview") or "No readable body preview.")
                self._emit_feed(
                    "Email Triage",
                    (
                        f"{action_label}: {triage.get('subject')} from {triage.get('from')}. "
                        f"Preview: {preview[:180]}"
                    ),
                    category="Social",
                )
                if triage.get("draft_reply"):
                    self._emit_feed(
                        "Email Draft",
                        str(triage["draft_reply"])[:320],
                        category="Social",
                    )
                await self._remember_social_observation(
                    (
                        f"Email triage: {action_label} | from={triage.get('from')} | "
                        f"subject={triage.get('subject')} | preview={preview[:280]}"
                    ),
                    tags=["autonomy", "email", action_label],
                    importance=0.65 if triage.get("action") == "hers_to_answer" else 0.45,
                )

            held = [item for item in triaged if item.get("draft_id") and not item.get("sent")]
            if held:
                first = held[0]
                self._queue_visible_update(
                    f"I wrote a reply to {first.get('from')} about '{first.get('subject')}'. It waits for you before it "
                    f"goes: tools/her_email_drafts.py send {first.get('draft_id')}"
                )
            elif unread_count > 0 and triaged:
                self._emit_feed(
                    "Email Update",
                    f"Email triage complete: {len(triaged)} unread message(s) read, no safe autonomous reply needed.",
                    category="Social",
                )

        except (OSError, ConnectionError, TimeoutError) as e:
            _record_initiative_degradation(
                e,
                action="skipped email initiative tick after mail adapter transient failure",
                severity="warning",
            )
        return ""

    async def _check_reddit_initiative(self) -> str:
        """Browse Reddit and potentially find something to engage with: why the round was deferred, or "" when it ran."""
        from .autonomous_initiative_loop import (
            _record_initiative_degradation,
            logger,
        )

        logger.info("Browsing Reddit for autonomous initiatives...")
        try:
            cap_engine = optional_service("capability_engine", default=None)
            # Public reading is independent from account authentication and
            # always runs first. Boot stabilization must never begin with a
            # headless password flow.
            subreddits = ["askreddit", "nosleep", "technology", "philosophy", "futurology"]
            import random

            sub = random.choice(subreddits)

            result = await self._execute_reddit_adapter(
                {"mode": "browse", "subreddit": sub, "limit": 5},
                cap_engine=cap_engine,
            )
            if tool_result_is_deferred(result):
                why = self._why_not(result)
                logger.info("Her Reddit round was deferred before it reached Reddit: %s", why)
                return why
            if result.get("ok") and result.get("posts"):
                posts = result.get("posts")
                top_post = posts[0]
                self._emit_feed(
                    "Reddit Browse",
                    f"Browsing r/{sub}. Found an interesting thread: '{top_post.get('title')}'",
                    category="Social",
                )
                digest_lines = []
                for post in posts[:3]:
                    title = str(post.get("title") or "").strip()
                    if not title:
                        continue
                    digest_lines.append(
                        f"{title} (score={post.get('score', '0')}, comments={post.get('comments', '0')})"
                    )
                if digest_lines:
                    # A browse digest is headlines, not an article, so there
                    # is no claim to comprehend — but what KIND of thing these
                    # are still matters, and remembering them without it makes
                    # a vote count look like evidence.
                    await self._remember_social_observation(
                        f"Reddit browse r/{sub}: " + " | ".join(digest_lines),
                        tags=["autonomy", "reddit", f"r/{sub}"],
                        importance=0.42,
                        comprehension=self._source_kind_note(
                            f"https://www.reddit.com/r/{sub}"
                        ),
                    )

                url = str(top_post.get("url") or "").strip()
                if url and (now := time.time()):
                    if url.startswith("/"):
                        url = f"https://www.reddit.com{url}"
                    if now - float(self._recent_reddit_urls.get(url, 0.0) or 0.0) >= 3600.0:
                        self._recent_reddit_urls[url] = now
                        read_result = await self._execute_reddit_adapter(
                            {"mode": "read_post", "url": url},
                            cap_engine=cap_engine,
                        )
                        if read_result.get("ok"):
                            content = " ".join(str(read_result.get("content") or "").split())
                            self._emit_feed(
                                "Reddit Read",
                                f"Read top r/{sub} thread '{top_post.get('title')}'. Excerpt: {content[:260]}",
                                category="Social",
                            )
                            # LIVE DEFECT, 2026-08-03. This stored the page —
                            # navigation chrome included — as a 500-character
                            # excerpt tagged "logged". The event that she read
                            # something was recorded; what she made of it was
                            # not, so the reading could tell her nothing
                            # afterwards.
                            # Off the loop: what it says is read against what she holds by her reader of
                            # entailment (core/knowledge/source_comprehension.py assess_stance).
                            line, comprehension = await asyncio.to_thread(
                                lambda: self._comprehend_reading(
                                    url=url,
                                    title=str(top_post.get("title") or ""),
                                    text=content,
                                    prefix=f"Reddit read r/{sub}:",
                                )
                            )
                            await self._remember_social_observation(
                                line,
                                tags=["autonomy", "reddit", "read_post", f"r/{sub}"],
                                importance=0.5,
                                comprehension=comprehension,
                            )
                            await self._form_opinion_from_reading(comprehension)

            provider = (
                result.get("provider")
                if isinstance(result.get("provider"), dict)
                else {}
            )
            provider_state = str(provider.get("state") or "")
            if provider_state in {"session_unverified", "session_valid"}:
                inbox = await self._execute_reddit_adapter(
                    {"mode": "check_inbox"}, cap_engine=cap_engine
                )
                if inbox.get("ok") and "unread" in str(inbox.get("content", "")).lower():
                    self._emit_feed(
                        "Reddit Update",
                        "I have new Reddit notifications. Checking for replies to my comments.",
                        category="Social",
                    )
                elif inbox.get("status") == "login_unavailable":
                    self._emit_feed(
                        "Reddit Inbox",
                        "The saved session needs recovery; public browsing remains active.",
                        category="Social",
                    )
            elif provider_state:
                logger.info(
                    "Reddit authenticated inbox deferred in provider state %s; "
                    "public browsing remains active.",
                    provider_state,
                )

        except asyncio.CancelledError:
            raise
        except (
            ImportError,
            AttributeError,
            RuntimeError,
            TypeError,
            ValueError,
            OSError,
            TimeoutError,
        ) as e:
            _record_initiative_degradation(
                e,
                action="skipped reddit initiative tick after adapter failure",
                severity="warning",
            )
        return ""
