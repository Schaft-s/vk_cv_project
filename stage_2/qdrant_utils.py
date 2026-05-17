"""
Фабрика QdrantClient: встроенный local (по умолчанию) или внешний server.

QDRANT_MODE=local  → QDRANT_STORAGE=stage_2/qdrant_local
QDRANT_MODE=server → QDRANT_URL=http://localhost:6333
"""
from pathlib import Path

from qdrant_client import QdrantClient

from stage_2 import config as cfg


def create_qdrant_client(*, mode=None, storage=None, url=None):
    """Создать клиент под выбранный режим из config или аргументов."""
    mode = (mode or cfg.QDRANT_MODE).lower().strip()
    storage = storage if storage is not None else cfg.QDRANT_STORAGE
    url = url if url is not None else cfg.QDRANT_URL

    if mode == "server":
        return QdrantClient(url=url)

    if mode != "local":
        raise ValueError(f"Unknown QDRANT_MODE={mode!r}. Use 'local' or 'server'.")

    if storage == ":memory:":
        return QdrantClient(":memory:")

    path = Path(storage)
    path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(path))


def describe_qdrant_backend(*, mode=None, storage=None, url=None):
    """Краткое описание бэкенда Qdrant для логов."""
    mode = (mode or cfg.QDRANT_MODE).lower().strip()
    storage = storage if storage is not None else cfg.QDRANT_STORAGE
    url = url if url is not None else cfg.QDRANT_URL
    if mode == "server":
        return f"server ({url})"
    if storage == ":memory:":
        return "local (:memory:)"
    return f"local (path={storage})"
