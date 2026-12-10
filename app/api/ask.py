from typing import Annotated

from fastapi import APIRouter, Depends
from langchain_core.language_models import BaseChatModel
from sqlalchemy.orm import Session

from app.ai.agent import build_agent
from app.ai.llm import get_llm
from app.db.session import get_db
from app.schemas.ask import ChatRequest, ChatResponse
from app.services.chat import answer


router = APIRouter()


@router.post("/ask")
def ask(
    payload: ChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    db: Annotated[Session, Depends(get_db)],
):
    return ChatResponse(answer=answer(db, payload.question, llm))


@router.post("/agent")
def ask_agent(
    payload: ChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
):
    agent = build_agent(llm)
    result = agent.invoke({
        "messages": [{"role": "user", "content": payload.question}],
    })
    final = result["messages"][-1]
    text = (final.text or "").strip()
    finish_reason = (final.response_metadata or {}).get("finish_reason")

    if not text:
        text = (
            "Пустой ответ модели"
            + (f" (finish_reason={finish_reason})" if finish_reason else "")
            + ". Для reasoning-моделей увеличь LLM_MAX_OUTPUT_TOKENS."
        )

    return ChatResponse(answer=text)
