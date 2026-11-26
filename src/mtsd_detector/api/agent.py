"""HTTP entry point for the MTSD operations agent."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from mtsd_detector.agent import (
    AgentRateLimitError,
    AgentUnavailableError,
    OperationsAgent,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/agent", tags=["agent"])


class AgentChatRequest(BaseModel):
    """One stateless agent turn with an optional RGB image attachment."""

    message: str = Field(min_length=1, max_length=6_000)
    image_base64: str | None = Field(default=None, max_length=5_600_000)
    allow_actions: bool = False


class AgentChatResponse(BaseModel):
    answer: str
    model: str
    tool_calls: list[dict[str, Any]]
    image_received: bool
    actions_enabled: bool


@router.post("/chat", response_model=AgentChatResponse)
async def agent_chat(
    payload: AgentChatRequest,
    request: Request,
) -> AgentChatResponse:
    """Ask the operations agent or explicitly permit an image task submission.

    Chat text and image bytes are not added to application logs. Read tools are
    always available; `submit_for_detection` is exposed only when an image is
    attached and `allow_actions` is true.
    """
    if not payload.message.strip():
        raise HTTPException(status_code=422, detail="message cannot be blank")
    agent: OperationsAgent | None = getattr(
        request.app.state,
        "agent_service",
        None,
    )
    if agent is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="operations agent is unavailable",
        )
    try:
        reply = await agent.chat(
            message=payload.message.strip(),
            image_base64=payload.image_base64,
            allow_actions=payload.allow_actions,
            app_state=request.app.state,
        )
    except AgentRateLimitError as error:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="agent request budget reached; retry later",
            headers={"Retry-After": str(error.retry_after_s)},
        ) from error
    except AgentUnavailableError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error
    except Exception as error:
        logger.exception(
            "operations agent request failed",
            extra={"error_type": type(error).__name__},
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="operations agent request failed",
        ) from error
    return AgentChatResponse(
        answer=reply.answer,
        model=reply.model,
        tool_calls=reply.tool_calls,
        image_received=payload.image_base64 is not None,
        actions_enabled=payload.allow_actions,
    )
