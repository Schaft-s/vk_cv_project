"""
Поиск по индексу: три варианта ранжирования.

  V1 — fusion по text_embed + img_embed (Qdrant ANN)
  V2 — V1 + BM25 по caption и OCR
  V3 — кандидаты V2 + Qwen reranker (нужен отдельный vLLM на 8016)

Онлайн: embed запроса через EMBED_URL, дальше Qdrant local/server.
"""
import json
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
from qdrant_client.models import FieldCondition, Filter, MatchValue

sys.path.insert(0, str(Path(__file__).parent.parent))
from stage_2 import config as cfg
from stage_2.qdrant_utils import create_qdrant_client


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class SearchResult:
    item_id: str = ""
    item_type: str = ""
    image_file: str = ""
    caption_1sent: str = ""
    ocr_text: str = ""
    emotion_class: str = ""
    has_img_embed: bool = False
    score: float = 0.0
    rank: int = 0


# ---------------------------------------------------------------------------
# Embedding helper
# ---------------------------------------------------------------------------

def embed_query(text, timeout=cfg.EMBED_TIMEOUT):
    """Эмбеддинг текстового запроса через vLLM /v1/embeddings."""
    payload = {
        "model": cfg.EMBED_MODEL,
        "input": text,
        "encoding_format": "float",
    }
    r = httpx.post(cfg.EMBED_URL, json=payload, timeout=timeout)
    r.raise_for_status()
    vec = r.json()["data"][0]["embedding"]
    arr = np.array(vec, dtype=np.float32)
    norm = np.linalg.norm(arr)
    if norm > 0:
        arr = arr / norm
    return arr


# ---------------------------------------------------------------------------
# BM25 loader
# ---------------------------------------------------------------------------

def _load_bm25():
    with open(cfg.BM25_PICKLE, "rb") as f:
        bm25 = pickle.load(f)
    with open(cfg.BM25_META, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return bm25, meta


# ---------------------------------------------------------------------------
# Payload → SearchResult
# ---------------------------------------------------------------------------

def _payload_to_result(payload, score):
    return SearchResult(
        item_id=payload.get("item_id", ""),
        item_type=payload.get("item_type", ""),
        image_file=payload.get("image_file", ""),
        caption_1sent=payload.get("caption_1sent", ""),
        ocr_text=payload.get("ocr_text", ""),
        emotion_class=payload.get("emotion_class", ""),
        has_img_embed=bool(payload.get("has_img_embed", False)),
        score=score,
    )


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------

class Retriever:
    def __init__(
        self,
        qdrant_mode: str = cfg.QDRANT_MODE,
        qdrant_storage: str = cfg.QDRANT_STORAGE,
        qdrant_url: str = cfg.QDRANT_URL,
        collection: str = cfg.COLLECTION_NAME,
    ):
        self._client = create_qdrant_client(
            mode=qdrant_mode,
            storage=qdrant_storage,
            url=qdrant_url,
        )
        self._collection = collection
        self._bm25 = None
        self._bm25_meta = None

    def _ensure_bm25(self):
        if self._bm25 is None:
            self._bm25, self._bm25_meta = _load_bm25()

    # ------------------------------------------------------------------
    # V1: vector fusion
    # ------------------------------------------------------------------

    def search_v1(
        self,
        query: str,
        top_k: int = cfg.TOP_K,
        n_candidates: int = cfg.VECTOR_CANDIDATES,
    ):
        q_emb = embed_query(query).tolist()

        txt_hits = self._client.search(
            collection_name=self._collection,
            query_vector=("text_embed", q_emb),
            limit=n_candidates,
            with_payload=True,
        )
        img_hits = self._client.search(
            collection_name=self._collection,
            query_vector=("img_embed", q_emb),
            limit=n_candidates,
            with_payload=True,
        )

        scores = {}
        for hit in txt_hits:
            scores[hit.id] = {"txt": hit.score, "img": 0.0, "payload": hit.payload}
        for hit in img_hits:
            if hit.id in scores:
                scores[hit.id]["img"] = hit.score
            else:
                scores[hit.id] = {"txt": 0.0, "img": hit.score, "payload": hit.payload}

        fused = []
        for sid, s in scores.items():
            payload = s["payload"]
            has_img = payload.get("has_img_embed", False)
            if has_img:
                final = cfg.W_TXT * s["txt"] + cfg.W_IMG * s["img"]
            else:
                final = s["txt"]
            fused.append((final, payload))

        fused.sort(key=lambda x: x[0], reverse=True)
        results = []
        for rank, (score, payload) in enumerate(fused[:top_k], start=1):
            r = _payload_to_result(payload, score)
            r.rank = rank
            results.append(r)
        return results

    # ------------------------------------------------------------------
    # V2: V1 + BM25 hybrid
    # ------------------------------------------------------------------

    def search_v2(
        self,
        query: str,
        top_k: int = cfg.TOP_K,
        n_candidates: int = cfg.VECTOR_CANDIDATES,
        n_bm25: int = cfg.BM25_CANDIDATES,
    ):
        self._ensure_bm25()

        q_emb = embed_query(query).tolist()

        txt_hits = self._client.search(
            collection_name=self._collection,
            query_vector=("text_embed", q_emb),
            limit=n_candidates,
            with_payload=True,
        )
        img_hits = self._client.search(
            collection_name=self._collection,
            query_vector=("img_embed", q_emb),
            limit=n_candidates,
            with_payload=True,
        )

        scores = {}

        def _add(hit, key):
            iid = hit.payload.get("item_id", str(hit.id))
            if iid not in scores:
                scores[iid] = {"txt": 0.0, "img": 0.0, "bm25": 0.0, "payload": hit.payload}
            scores[iid][key] = hit.score

        for h in txt_hits:
            _add(h, "txt")
        for h in img_hits:
            _add(h, "img")

        # BM25
        tokens = query.lower().split()
        bm25_scores_raw = self._bm25.get_scores(tokens)
        max_bm25 = float(bm25_scores_raw.max()) if bm25_scores_raw.max() > 0 else 1.0
        top_bm25_idx = np.argsort(bm25_scores_raw)[::-1][:n_bm25]

        for bidx in top_bm25_idx:
            bscore = float(bm25_scores_raw[bidx])
            if bscore <= 0:
                break
            meta_entry = self._bm25_meta[bidx]
            iid = meta_entry["item_id"]
            norm_bm25 = bscore / max_bm25
            if iid in scores:
                scores[iid]["bm25"] = norm_bm25
            else:
                # BM25-only candidate: need payload — fetch from Qdrant by item_id filter
                hits = self._client.search(
                    collection_name=self._collection,
                    query_vector=("text_embed", q_emb),
                    query_filter=Filter(
                        must=[FieldCondition(key="item_id", match=MatchValue(value=iid))]
                    ),
                    limit=1,
                    with_payload=True,
                )
                if hits:
                    scores[iid] = {
                        "txt": hits[0].score,
                        "img": 0.0,
                        "bm25": norm_bm25,
                        "payload": hits[0].payload,
                    }

        fused = []
        for iid, s in scores.items():
            payload = s["payload"]
            has_img = payload.get("has_img_embed", False)
            img_part = cfg.W_IMG * s["img"] if has_img else 0.0
            final = cfg.W_TXT * s["txt"] + img_part + cfg.W_BM25 * s["bm25"]
            fused.append((final, payload))

        fused.sort(key=lambda x: x[0], reverse=True)
        results = []
        for rank, (score, payload) in enumerate(fused[:top_k], start=1):
            r = _payload_to_result(payload, score)
            r.rank = rank
            results.append(r)
        return results

    # ------------------------------------------------------------------
    # V3: V2 candidates + Qwen reranker
    # ------------------------------------------------------------------

    def search_v3(
        self,
        query: str,
        top_k: int = cfg.TOP_K,
        rerank_candidates: int = cfg.RERANK_CANDIDATES,
    ):
        candidates = self.search_v2(
            query,
            top_k=rerank_candidates,
            n_candidates=max(rerank_candidates, cfg.VECTOR_CANDIDATES),
            n_bm25=max(rerank_candidates, cfg.BM25_CANDIDATES),
        )

        if not candidates:
            return []

        documents = []
        for c in candidates:
            parts = []
            if c.caption_1sent:
                parts.append(c.caption_1sent)
            if c.ocr_text:
                parts.append(f"Text on image: {c.ocr_text}")
            documents.append(" ".join(parts) if parts else c.item_id)

        payload_req = {
            "model":     cfg.RERANK_MODEL,
            "query":     query,
            "documents": documents,
        }
        r = httpx.post(cfg.RERANK_URL, json=payload_req, timeout=cfg.RERANK_TIMEOUT)
        r.raise_for_status()
        rerank_data = r.json()

        # vLLM /v1/rerank response: {"results": [{"index": 0, "relevance_score": 0.9}, ...]}
        results_raw = rerank_data.get("results", rerank_data.get("data", []))
        scored = sorted(results_raw, key=lambda x: x.get("relevance_score", 0.0), reverse=True)

        results = []
        for rank, item in enumerate(scored[:top_k], start=1):
            orig = candidates[item["index"]]
            orig.score = float(item.get("relevance_score", orig.score))
            orig.rank = rank
            results.append(orig)
        return results
