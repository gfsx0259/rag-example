from enum import StrEnum
import os
from pathlib import Path
import sys

from openai import OpenAI
from pgvector import Vector
import psycopg
from pgvector.psycopg import register_vector

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

LLM_BASE_URL = os.environ["LLM_BASE_URL"]
LLM_API_KEY = os.environ["LLM_API_KEY"]
LLM_MODEL = os.environ["LLM_MODEL"]
LLM_MAX_OUTPUT_TOKENS = int(os.environ.get("LLM_MAX_OUTPUT_TOKENS", "512"))

# Chat-модель не умеет эмбеддинги — для индексации/поиска нужна embedding-модель.
EMBEDDING_MODEL = os.environ.get(
    "EMBEDDING_MODEL",
    "nvidia/nemotron-3.5-embed-1b:free",
)
DIMENSIONS = 768

DATABASE_URL = os.environ["DATABASE_URL"]

client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)


def embed(texts: list[str]) -> list[list[float]]:
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
        dimensions=DIMENSIONS,
    )
    return [item.embedding for item in sorted(response.data, key=lambda x: x.index)]


def index_documents():
    paths = (BASE_DIR / "data" / "docs").glob("*")
    doc_texts = [path.read_text() for path in paths]

    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS chunks (
                id SERIAL PRIMARY KEY,
                content TEXT NOT NULL,
                embedding vector({DIMENSIONS}) NOT NULL
            )
        """)
        register_vector(conn)

        vectors = embed(texts=doc_texts)

        for text, vector in zip(doc_texts, vectors):
            conn.execute(
                """
                INSERT INTO chunks (content, embedding)
                VALUES (%s, %s)
                """, (text, Vector(vector))
            )


def search(question: str, top_k: int = 3):
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)

        question_vector = Vector(
            embed([question])[0]
        )

        return conn.execute(
            """
            SELECT id, content, embedding <=> %s AS distance
            FROM chunks
            ORDER BY distance
                LIMIT %s
            """, (question_vector, top_k)
        ).fetchall()


def answer(question: str, rows) -> str:
    context = "\n\n".join(content for _, content, _ in rows)
    response = client.chat.completions.create(
        model=LLM_MODEL,
        max_tokens=LLM_MAX_OUTPUT_TOKENS,
        messages=[
            {
                "role": "system",
                "content": (
                    "Отвечай кратко и только на основе переданного контекста. "
                    "Если в контексте нет ответа — так и скажи."
                ),
            },
            {
                "role": "user",
                "content": f"Контекст:\n{context}\n\nВопрос: {question}",
            },
        ],
    )
    return response.choices[0].message.content or ""


def main():
    if "index" in sys.argv:
        index_documents()
        print("Документы проиндексированы")
        return

    while True:
        question = input("Введите вопрос: ")
        rows = search(question)

        for id, content, distance in rows:
            print(f"ID: {id} | Distance: {distance:.4f}")
            print(content)
            print("---------------------")

        print("Ответ:")
        print(answer(question, rows))
        print("=====================")


if __name__ == "__main__":
    main()
