"""Her own passes, the ones nobody is at the keyboard for, and the standing yes Bryan gave each.

A pass of hers that works a goal she set herself, keeps a person company at the desk, or sends a reply she wrote has
no person to confirm a call. Each has a standing grant in core/executive/standing_authority.py, bounded to its own
tools and its own origin; what each grant lets through is here, with what each tool may take. Lifted out of
standing_authority.py, which passed its 2,000-line ceiling when the desk grant took its third tool (16 November 2026).
"""

from __future__ import annotations

from typing import Any

from core.executive.execution_policy import normalize_tool_name

__all__ = [
    "BRYANS_STANDING_YES",
    "HIS_YES_GRANT",
    "HIS_YES_ORIGIN",
    "HIS_YES_SCOPES",
    "HIS_WORD_GRANT",
    "HIS_WORD_ORIGIN",
    "HIS_WORD_SCOPES",
    "DESK_COMPANY_GRANT",
    "DESK_COMPANY_ORIGIN",
    "DESK_COMPANY_TOOLS",
    "MAIL_REPLY_GRANT",
    "MAIL_REPLY_ORIGIN",
    "MAIL_REPLY_TOOLS",
    "OWN_GOAL_GRANT",
    "OWN_GOAL_ORIGIN",
    "OWN_GOAL_TOOLS",
    "OWN_TIME_GRANT",
    "OWN_TIME_ORIGIN",
    "OWN_TIME_TOOLS",
    "PRACTICE_GAME_GRANT",
    "PRACTICE_GAME_ORIGIN",
    "PRACTICE_GAME_TOOLS",
    "STANDING_YES_MODALITIES",
    "carries_bryans_standing_yes",
    "counted_already",
    "her_passes_allow",
]

#: Her own tools for a goal she set herself (core/skills/her_draft.py), the eight
#: core.skills.catalog_policy.HER_GOAL_TOOLS names (a test holds the two equal).
#: Each acts only inside a git worktree of her source that she works the goal in, but what_went_wrong and
#: how_i_am_running, which only read what her runtime records and measures of itself, in her own process.
OWN_GOAL_TOOLS = frozenset({"check_draft", "edit_draft", "find_in_source", "how_i_am_running", "look_up", "my_goal",
                            "nothing_to_change", "offer_draft", "read_source", "search_the_web", "what_went_wrong"})
#: What each takes, and the arguments among them that name a place in her workspace.
_OWN_GOAL_ARGUMENTS = {
    "what_went_wrong": frozenset({"subsystem", "since_seconds"}),
    "read_source": frozenset({"path", "from_line"}),
    "find_in_source": frozenset({"pattern", "where"}),
    # What she needs to know, in her library and, where she is online, on the web (Bryan, 26 November 2026: "Internet if
    # she has it of course").
    "look_up": frozenset({"query"}),
    "search_the_web": frozenset({"query"}),
    "edit_draft": frozenset({"path", "old_text", "new_text"}),
    "check_draft": frozenset({"tests"}),
    "offer_draft": frozenset({"summary"}),
    "nothing_to_change": frozenset({"what_came_of_it"}),
    "my_goal": frozenset(),
    "how_i_am_running": frozenset(),
}
#: The pass that works a goal of hers (core.agency.her_goal_at_work.ORIGIN).
OWN_GOAL_ORIGIN = "her_goal_background"
#: The grant that is Bryan's standing yes to that work.
OWN_GOAL_GRANT = "aura.own-goal-work"

#: Her tools at the desk (core/skills/at_the_desk.py), the core.skills.catalog_policy.DESK_COMPANY_TOOLS names (a test
#: holds the two equal), and what each takes.
DESK_COMPANY_TOOLS = frozenset({"point_at_on_screen", "show_page", "reveal_file"})
_DESK_COMPANY_ARGUMENTS = {"point_at_on_screen": frozenset({"words"}), "show_page": frozenset({"url"}),
                           "reveal_file": frozenset({"path"})}
#: Her turn at the desk while she keeps a person company (core.brain.her_unprompted_turn.DESK_ORIGIN).
DESK_COMPANY_ORIGIN = "her_desk_company"
#: The grant that is Bryan's standing yes to what she does on the screen while keeping company.
DESK_COMPANY_GRANT = "aura.desk-company"
#: Her replies to people who wrote to her (core/skills/her_replies_to_mail.py), sent by her mail round: the tool,
#: what a reply takes (the rest are the adapter's own defaults, filled in before a call is rated), the round's origin
#: when it sends, and the grant that is Bryan's standing yes to them. ``mailbox_selection`` says which mail a check or a search looks at;
#: from 8 December until it was listed here, its default refused every reply she sent.
MAIL_REPLY_TOOLS = frozenset({"email_adapter"})
_MAIL_REPLY_ARGUMENTS = frozenset(
    {"mode", "uid", "body", "in_reply_to", "references", "limit", "query", "mailbox_selection"})
MAIL_REPLY_ORIGIN = "her_mail_reply"
MAIL_REPLY_GRANT = "aura.own-mail-replies"
#: A reminder a person asked for, come due (core/agency/reminders_delivered.py): it goes to their desktop as a
#: notification, the tool and what it takes, the origin of the call, and the grant that lets it go out. The person who
#: asked to be reminded is the yes; nothing is sent that is not the text of a reminder of theirs now due.
REMINDER_DUE_TOOLS = frozenset({"notify_user"})
_REMINDER_DUE_ARGUMENTS = frozenset({"title", "message", "sound"})
REMINDER_DUE_ORIGIN = "her_reminder_due"
REMINDER_DUE_GRANT = "aura.reminder-due"
#: A practice game of hers against the world's other player, where her results vary (core/agency/
#: practising_between_games.py, core/agency/where_her_results_vary.py): the tool, what it takes, her practice's origin,
#: and the grant that is Bryan's standing yes to it (27 November 2026, asked and answered: "Yes, add the grant").
PRACTICE_GAME_TOOLS = frozenset({"computer_use"})
_PRACTICE_GAME_ARGUMENTS = frozenset({"action", "target"})
_PRACTICE_GAME_TARGET = frozenset({"goal", "success_when", "target_app", "max_seconds", "narrate", "resume"})
PRACTICE_GAME_ORIGIN = "her_practice"
PRACTICE_GAME_GRANT = "aura.practice-games"
#: Standing access to what she has made, her library and her own source during her own time. Bryan,
#: 27 November 2026: "she shouldnt be blind to her own autonomous activity". LIVE 28 November 2026, with no tool in her
#: turn on her own time, she told him she could not read a program she had made that morning.
OWN_TIME_TOOLS = frozenset({"what_she_made", "look_up", "read_source", "find_in_source"})
_OWN_TIME_ARGUMENTS = {"what_she_made": frozenset({"name", "part"}), "look_up": frozenset({"query"}),
                       "read_source": frozenset({"path", "from_line"}), "find_in_source": frozenset({"pattern", "where"})}
#: The origin and grant for governed reading on her own time.
OWN_TIME_ORIGIN = "her_own_time"
OWN_TIME_GRANT = "aura.own-time-reading"
#: What she does for her own ends or for Bryan's (core.cognition.invoking_herself). Bryan, 29 November 2026: "I do give
#: permission for Aura to control mg screen or reach outside the Mac. To whatever extent. Her own tasks and goals or for
#: mine/communicating." And on the 30th, where she had been asking him of anything that could have come from what she
#: had read: "My yes should only be needed for a very select few things. Aura should otherwise have autonomy, be able to
#: reach beyond mac, use any part of her capabilities or mind etc." What she does for somebody else has another origin,
#: which this yes is not for.
HIS_YES_ORIGIN = "her_with_his_yes"
#: The grant that is that yes.
HIS_YES_GRANT = "aura.his-yes-to-screen-and-outside"
#: All she does but what cannot be told. Until 30 November 2026 her own state was left out, and with it every skill that
#: keeps anything. Asked that day whether she should also run commands, install software and make other system changes
#: without asking, and told that what she had read could lead her to run one, Bryan said: "Yes to the question".
HIS_YES_SCOPES = ("status", "pure_compute", "read_only", "sandboxed_compute", "read_write_artifacts", "state_mutation",
                  "foreground_browser_dialogue", "foreground_desktop_control", "external_io", "privileged_mutation")
#: One act he was shown whole and confirmed at the Mac (core.understanding.doing_what_he_said_yes_to), and the grant
#: that is that yes. It is for the skill whose act is being done, while it is done, and can be for any of hers.
HIS_WORD_ORIGIN = "her_with_his_word"
HIS_WORD_GRANT = "aura.his-word-on-one-act"
HIS_WORD_SCOPES = (*HIS_YES_SCOPES, "unknown")
#: The grants whose lease is Bryan's yes to a call nobody is there to confirm (core/capabilities/permission_model.py),
#: and for each, the modalities a call within it reaches that are off unless someone says otherwise.
BRYANS_STANDING_YES = frozenset({OWN_GOAL_GRANT, DESK_COMPANY_GRANT, MAIL_REPLY_GRANT, REMINDER_DUE_GRANT,
                                 PRACTICE_GAME_GRANT, OWN_TIME_GRANT, HIS_YES_GRANT, HIS_WORD_GRANT})
STANDING_YES_MODALITIES = {MAIL_REPLY_GRANT: frozenset({"email", "network_write"}),
                           HIS_YES_GRANT: frozenset({"email", "network_write", "cloud_write"}),
                           HIS_WORD_GRANT: frozenset({"email", "network_write", "cloud_write", "file_delete", "camera"})}


def _in_his_word(name: str) -> bool:
    """Whether a tool is the skill of the act he confirmed, which is being done now."""
    from core.skills.where_it_goes import being_done_by_his_word

    return bool(name) and name == normalize_tool_name(being_done_by_his_word())


def carries_bryans_standing_yes(origin: Any, tool_name: Any) -> bool:
    """Whether this is a call Bryan said yes to in advance, for a pass of hers nobody is at the keyboard for.

    Her goal tools from her goal pass ("She can do it without me", 9 November 2026), her desk tools from her turn at
    the desk ("full companion ... im giving you permission to work with whatever permissions she needs", 15 November
    2026), her replies from her mail round ("she should send email responses on her own", 15 November 2026), what she
    does for her ends or his (29 and 30 November 2026), and an act he confirmed at the Mac, while it is done.
    Everything else about the call still applies: its lease, the Will, and the permission model's check of that
    lease.
    """
    source, name = str(origin or ""), normalize_tool_name(tool_name)
    return ((source == OWN_GOAL_ORIGIN and name in OWN_GOAL_TOOLS)
            or (source == DESK_COMPANY_ORIGIN and name in DESK_COMPANY_TOOLS)
            or (source == MAIL_REPLY_ORIGIN and name in MAIL_REPLY_TOOLS)
            or (source == REMINDER_DUE_ORIGIN and name in REMINDER_DUE_TOOLS)
            or (source == PRACTICE_GAME_ORIGIN and name in PRACTICE_GAME_TOOLS)
            or (source == OWN_TIME_ORIGIN and name in OWN_TIME_TOOLS)
            or (source == HIS_YES_ORIGIN and bool(name))
            or (source == HIS_WORD_ORIGIN and _in_his_word(name)))


def her_passes_allow(policy: str, tool_name: str, arguments: dict[str, Any]) -> tuple[bool, str] | None:
    """What the argument policy of one of her own passes says of this call; None when ``policy`` is none of theirs."""
    if policy == "her_mail_reply":
        from core.skills.her_replies_to_mail import sends_without_asking

        if tool_name not in MAIL_REPLY_TOOLS:
            return False, "her_mail_reply_tool_mismatch"
        if not sends_without_asking():
            return False, "her_mail_reply_waits_for_bryan"
        if str(arguments.get("mode") or "").strip().lower() != "reply":
            return False, "her_mail_reply_is_only_a_reply"
        # Judged by what the call carries: the adapter authorizes its whole input model, every field it has
        # at None included, and a reply that names a recipient or a subject of its own is not a reply.
        if {key for key, value in arguments.items() if value not in (None, "")} - _MAIL_REPLY_ARGUMENTS:
            return False, "her_mail_reply_arguments_unsupported"
        if not str(arguments.get("uid") or "").strip() or not str(arguments.get("body") or "").strip():
            return False, "her_mail_reply_names_no_message_or_says_nothing"
        return True, "her_mail_reply"
    if policy == "her_practice_game":
        return _a_practice_game_allowed(tool_name, arguments)
    if policy == "with_his_yes":
        # What it may do is bounded by the grant's scopes, and where it may go by what it is given.
        from core.skills.where_it_goes import may_go_into

        return (True, "with_his_yes") if may_go_into(tool_name, arguments) else (False, "with_his_yes_goes_into_nowhere_new")
    if policy == "with_his_word":
        return (True, "with_his_word") if _in_his_word(tool_name) else (False, "with_his_word_is_for_another_act")
    if policy == "reminder_due":
        if tool_name not in REMINDER_DUE_TOOLS:
            return False, "reminder_due_tool_mismatch"
        if {key for key, value in arguments.items() if value not in (None, "")} - _REMINDER_DUE_ARGUMENTS:
            return False, "reminder_due_arguments_unsupported"
        from core.agency.reminders_delivered import authorizes_reminder_notification

        if not authorizes_reminder_notification(arguments.get("title"), arguments.get("message")):
            return False, "reminder_due_has_no_matching_delivery_claim"
        return True, "reminder_due"
    if policy == "desk_company":
        if tool_name not in DESK_COMPANY_TOOLS:
            return False, "desk_company_tool_mismatch"
        if set(arguments) - _DESK_COMPANY_ARGUMENTS[tool_name]:
            return False, "desk_company_arguments_unsupported"
        named = {"point_at_on_screen": "words", "show_page": "url", "reveal_file": "path"}[tool_name]
        if not str(arguments.get(named) or "").strip():
            return False, "desk_company_names_nothing"
        if tool_name == "show_page":
            from urllib.parse import urlsplit

            page = urlsplit(str(arguments.get("url") or "").strip())
            if page.scheme.lower() not in {"http", "https"} or not page.hostname or page.username or page.password:
                return False, "desk_company_shows_only_a_web_page"
        return True, "desk_company"
    if policy == "her_own_time_reading":
        if tool_name not in OWN_TIME_TOOLS:
            return False, "her_own_time_tool_mismatch"
        if {key for key, value in arguments.items() if value not in (None, "")} - _OWN_TIME_ARGUMENTS[tool_name]:
            return False, "her_own_time_arguments_unsupported"
        for key in ("path", "where"):
            text = str(arguments.get(key) or "")
            if text.startswith(("/", "~")) or ".." in text.replace("\\", "/").split("/"):
                return False, "her_own_time_place_outside_her_source"
        return True, "her_own_time_reading"
    if policy == "her_goal_work":
        if tool_name not in OWN_GOAL_TOOLS:
            return False, "her_goal_tool_mismatch"
        if set(arguments) - _OWN_GOAL_ARGUMENTS[tool_name]:
            return False, "her_goal_arguments_unsupported"
        # The tools refuse a path outside her workspace themselves; a lease is not
        # issued for one that names a place by climbing or from the root.
        places = [arguments.get(key) for key in ("path", "where") if arguments.get(key)]
        places += list(arguments.get("tests") or [])
        for place in places:
            text = str(place or "")
            if text.startswith(("/", "~")) or ".." in text.replace("\\", "/").split("/"):
                return False, "her_goal_place_outside_her_workspace"
        return True, "her_goal_work"
    return None


def counted_already(policy: str, tool_name: str, arguments: dict[str, Any]) -> str:
    """Why a call a grant of Bryan's allows takes nothing from that grant's count, or "" where it takes one.

    Bryan, 15 December 2026, of the day's practice games: a game she goes on with "should count as the same game",
    and games in a stretch of practice somebody asked her for "should count as permission". Everything else the grant
    asks of the call is still asked of it (her_passes_allow). Reads what her practice keeps; blocks.
    """
    if policy != "her_practice_game" or tool_name not in PRACTICE_GAME_TOOLS:
        return ""
    return a_practice_game_counted_already(arguments)


def a_practice_game_counted_already(arguments: dict[str, Any]) -> str:
    """Why the practice game this call plays was counted already, or "": a game gone on with whose last stretch played
    some of it, or a game in a stretch of practice asked for at the board it is played at."""
    import json

    try:
        target = json.loads(str(arguments.get("target") or "{}"))
    except ValueError:
        return ""
    if not isinstance(target, dict):
        return ""
    app = str(target.get("target_app") or "")
    if not app:
        return ""
    from core.agency.practising_between_games import the_asked_stretch
    from core.skills.screen_pursuit_board_of_pieces import (
        the_app_kept_under,
        what_a_practice_game_kept_was_begun_for,
    )

    asked = the_asked_stretch()
    if asked is not None and the_app_kept_under(asked.board) == app:
        return "her_practice_game_in_a_stretch_asked_for"
    # A stretch that played none of the game is not the game going on: a game that cannot be gone on with is counted
    # each time it is tried, as it was before, and the day's count still ends it.
    if target.get("resume") is True and (what_a_practice_game_kept_was_begun_for(app) or {}).get("moved_on") is True:
        return "her_practice_game_gone_on_with"
    return ""


def _a_practice_game_allowed(tool_name: str, arguments: dict[str, Any]) -> tuple[bool, str]:
    """A practice game and nothing else: a pursuit in the board application she last played, its goal the practice
    game's own, and nobody at the machine for as long as her practice waits for (practising_between_games
    .nobody_at_the_machine)."""
    import json
    import re

    if tool_name not in PRACTICE_GAME_TOOLS:
        return False, "her_practice_game_tool_mismatch"
    # Judged by what the call carries: the skill authorizes its whole input model, and a pursuit names no point on
    # the screen, so its coordinates stand at their defaults. LIVE 27 November 2026 they came as 0, not None, and the
    # first practice game under this grant was refused for carrying them.
    carried = {key for key, value in arguments.items()
               if value not in (None, "") and not (key in ("x", "y") and value == 0)}
    if carried - _PRACTICE_GAME_ARGUMENTS:
        return False, "her_practice_game_arguments_unsupported"
    if str(arguments.get("action") or "") != "pursue_on_screen":
        return False, "her_practice_game_is_only_a_game"
    try:
        target = json.loads(str(arguments.get("target") or "{}"))
    except ValueError:
        return False, "her_practice_game_target_unreadable"
    if not isinstance(target, dict) or set(target) - _PRACTICE_GAME_TARGET:
        return False, "her_practice_game_target_unsupported"
    # A practice game kept at the end of her last one is gone on with in the next, each within its own lease: the
    # same game, in the same application, for the same goal.
    if "resume" in target and target["resume"] is not True:
        return False, "her_practice_game_target_unsupported"
    if not re.fullmatch(r"Play a game against the other player, with the other player's strength set to \d+\.",
                        str(target.get("goal") or "")):
        return False, "her_practice_game_goal_is_not_a_practice_game"
    from core.agency.practising_between_games import nobody_at_the_machine, the_boards_she_keeps
    from core.skills.a_game_of_hers_under_way import a_game_asked_for_holds
    from core.skills.screen_pursuit_board_of_pieces import the_app_kept_under

    app = str(target.get("target_app") or "")
    if not app or app not in {the_app_kept_under(name) for name, _written in the_boards_she_keeps()}:
        return False, "her_practice_game_is_not_at_a_board_she_keeps"
    if a_game_asked_for_holds(app):
        return False, "her_practice_game_waits_for_a_game_asked_for"
    if not nobody_at_the_machine():
        return False, "her_practice_game_waits_while_someone_is_at_the_machine"
    return True, "her_practice_game"
