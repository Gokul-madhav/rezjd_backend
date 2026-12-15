"""Buddy, the signed-in assistant. See app/services/assistant.py for its limits."""
from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app import config
from app.ai.engine import AITaskDisabled, AITaskError
from app.ai_access import limit_reached
from app.auth import AuthUser, get_current_user
from app.db.models import User
from app.deps import get_current_db_user, get_db, get_store_dep
from app.rate_limit import user_rate_limit
from app.services import assistant
from app.services.assistant_tools import Turn
from app.services.store import AppStore, UsageLimitReached

router = APIRouter(prefix="/assistant", tags=["assistant"])


class ChatMessage(BaseModel):
    # Only these roles: a client cannot add system text or fake tool results.
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4_000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=40)
    page: str = Field(default="", max_length=100, pattern=r"^(/[A-Za-z0-9/_-]*)?$")


class ChangeLine(BaseModel):
    label: str
    before: Optional[str] = None
    after: str


class ProposedAction(BaseModel):
    id: str
    title: str
    lines: list[ChangeLine]
    danger: bool
    expires_at: int


class PageLink(BaseModel):
    label: str
    to: str


class ChatResponse(BaseModel):
    reply: str
    actions: list[ProposedAction] = Field(default_factory=list)
    links: list[PageLink] = Field(default_factory=list)
    #: True when the message held a card number: the client must forget it.
    removed: bool = False


class DecisionRequest(BaseModel):
    accept: bool


class DecisionResponse(BaseModel):
    applied: bool
    message: str
    area: Optional[str] = None


def _turn(
    auth_user: AuthUser = Depends(get_current_user),
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
    store: AppStore = Depends(get_store_dep),
) -> Turn:
    return Turn(db=db, auth=auth_user, user=user, store=store)


@router.post(
    "/chat", response_model=ChatResponse,
    dependencies=[Depends(user_rate_limit("assistant", config.RATE_LIMIT_ASSISTANT_PER_MINUTE))],
)
def chat(payload: ChatRequest, turn: Turn = Depends(_turn)):
    """Answer one message. May propose changes; never makes one."""
    last = payload.messages[-1]
    text = last.content.strip()
    if last.role != "user" or not text:
        raise HTTPException(status_code=400, detail="Write a message first.")
    if len(text) > assistant.MAX_MESSAGE_CHARS:
        raise HTTPException(
            status_code=422, detail=f"Please keep messages under {assistant.MAX_MESSAGE_CHARS:,} characters.")
    if assistant.hide_card_numbers(text) != text:
        return ChatResponse(
            reply="That looks like a card number, so I removed it and did not pass it on. Please never share card, "
                  "bank, UPI or password details here. Payments happen only in the secure checkout on the Plans page.",
            removed=True,
        )
    try:
        assistant.ensure_available()
        turn.store.use_assistant(turn.auth.uid)
        return assistant.chat(turn, [m.model_dump() for m in payload.messages], payload.page)
    except UsageLimitReached as exc:
        raise limit_reached(exc) from exc
    except AITaskDisabled as exc:
        raise HTTPException(status_code=404, detail="Buddy's chat is switched off right now.") from exc
    except AITaskError as exc:
        raise HTTPException(status_code=502, detail="Buddy could not answer just now. Please try again.") from exc


@router.post(
    "/actions/{action_id}", response_model=DecisionResponse,
    dependencies=[Depends(user_rate_limit("assistant_action", config.RATE_LIMIT_ASSISTANT_PER_MINUTE * 3))],
)
def decide(action_id: str, payload: DecisionRequest, turn: Turn = Depends(_turn)):
    """The user's Confirm or Cancel on a proposed change."""
    if len(action_id) != 32 or not action_id.isalnum():
        raise HTTPException(status_code=410, detail="This request has expired. Please ask Buddy again.")
    return assistant.decide(turn, action_id, payload.accept)
