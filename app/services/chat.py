from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from sqlalchemy.orm import Session

from app.ai.prompts import SYSTEM_PROMPT
from app.services.knowledge import get_context


def _empty_answer_message(finish_reason: str | None) -> str:
    return (
        "Пустой ответ модели"
        + (f" (finish_reason={finish_reason})" if finish_reason else "")
        + ". Для reasoning-моделей увеличь LLM_MAX_OUTPUT_TOKENS или повтори запрос."
    )


def answer(db: Session, question: str, llm: BaseChatModel) -> str:
    context = get_context(db, question)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "Контекст: {context}. Вопрос: {question}"),
    ])
    chain = prompt | llm

    # Free reasoning-модели иногда тратят весь max_tokens на reasoning
    # и отдают пустой content — один повтор обычно помогает.
    last_finish_reason = None
    for _ in range(2):
        message = chain.invoke({"context": context, "question": question})
        text = (message.text or "").strip()
        last_finish_reason = (message.response_metadata or {}).get("finish_reason")
        if text:
            return text

    return _empty_answer_message(last_finish_reason)
