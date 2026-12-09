"""Conversation ownership used by the task ledger and its recovery path."""

from core.conversation.our_shared_past import current_shared_past_scope
from core.conversation.session_scope import current_conversation_session
from core.runtime.principal_context import current_relational_principal


def current_task_scope() -> list[str]:
    scope = current_shared_past_scope()
    if scope is not None:
        return [scope.principal_id, scope.session_id, scope.principal_surface]
    principal, session = current_relational_principal(), current_conversation_session()
    return [principal, session, ""] if principal or session else []
