import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ai.embeddings import embed
from app.config import BASE_DIR
from app.db.session import SessionLocal
from app.repositories.chunks import add_chunks


def main() -> None:
    paths = sorted((BASE_DIR / "data" / "docs").glob("*.md"))
    texts = [path.read_text(encoding="utf-8") for path in paths]
    vectors = embed(texts)

    with SessionLocal.begin() as db:
        add_chunks(db, texts, vectors)

    print(f"Проиндексировано документов: {len(texts)}")


if __name__ == "__main__":
    main()
