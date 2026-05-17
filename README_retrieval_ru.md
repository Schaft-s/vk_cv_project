# Stage 2: индекс, поиск, оценка, demo

Qdrant (встроенный local), три варианта ранжирования, автоматический eval и ручная проверка.

---

## Сервисы

### Embedding (обязательно для поиска)

```bash
vllm serve Qwen/Qwen3-VL-Embedding-8B \
  --runner pooling \
  --gpu-memory-utilization 0.90 \
  --max-model-len 32768 \
  --mm-processor-cache-gb 0 \
  --port 8015
```

Проверено на **vLLM 0.16**. Эндпоинт: `http://127.0.0.1:8015/v1/embeddings`  
(лучше `127.0.0.1`, не `localhost` — в некоторых окружениях IPv6 ломает httpx).

### Reranker (только для V3, в сдаче не гоняли)

Аналогично, порт **8016**, модель `Qwen/Qwen3-VL-Reranker-8B`.  
В итоговом прогоне V3 не включали: на стенде были баги vLLM с reranker’ом, времени добить не хватило (локально пробовал).

### Генерация стикера (опционально)

OpenRouter или прокси:

```bash
export OPENROUTER_API_KEY=sk-or-v1-...
export OPENROUTER_BASE_URL=http://HOST:9090/openrouter/v1   # опционально
export GEN_MODEL=sourceful/riverflow-v2-fast-preview
```

---

## Переменные окружения (типичный сетап)

```bash
export DATASET_ROOT=collected_dataset
export QDRANT_MODE=local
export QDRANT_STORAGE=stage_2/qdrant_local
export EMBED_URL=http://127.0.0.1:8015/v1/embeddings
```

---

## 1. Сборка индекса

```bash
python stage_2/build_index.py --recreate
```

- Qdrant collection `stickers_and_postcards`, векторы `text_embed` + `img_embed` (dim=4096)  
- BM25 → `stage_2/indices/bm25.pkl`

Если меняли версию `qdrant-client` и ловите `ValidationError` на `metadata` — удалите старый индекс:

```bash
rm -rf stage_2/qdrant_local
python stage_2/build_index.py --recreate
```

Рабочая фиксация: `qdrant-client>=1.9.0,<1.14.0` (см. `requirements.txt`).

---

## 2. Тестовые запросы

```bash
python stage_2/test_queries.py
```

| Файл | Содержимое |
|------|------------|
| `stage_2/test_queries.json` | ~100 sticker (из `labeled_queries`) + ~30 postcard |
| `stage_2/manual_queries.json` | 30+10 для ручной проверки |

Для открыток запросы — **короткие перефразы OCR**, не копия строки с картинки (чтобы BM25 не давал «бесплатные» 100%).

---

## 3. Автоматическая оценка

```bash
python stage_2/evaluate.py --variant all
```

По умолчанию считаются **V1 и V2**. V3: `--with-rerank` или `ENABLE_RERANK=1`.

Результаты:

- `outputs_stage2/metrics.json`  
- `outputs_stage2/per_query_v1.json`, `per_query_v2.json`

Метрики: **Recall@1/5/10**, **MRR@10** — бинарно «есть ли хотя бы один релевантный id в top-k». Разбивка: `all`, `sticker_label`, `postcard_ocr`.

---

## 4. Ручная валидация

```bash
python stage_2/manual_validate.py --variant 2 --top-k 10
python stage_2/manual_validate.py --resume
```

На каждый запрос — сетка top-10, в терминале отмечаете нерелевантные ранги.  
Метрика: **Precision@10** (ваше суждение, без опоры на `labeled_queries`).

Выход:

- `outputs_stage2/manual_grids/qNN_*.png`  
- `outputs_stage2/manual_validation.json`

Имеет смысл, когда автолейблы узкие, а визуально ответ нормальный — или наоборот.

---

## 5. Demo

**Поиск:**

```bash
python stage_2/demo_search.py --variant 2 --top-k 10
python stage_2/demo_search.py --generate   # + генерация стикера
```

Сетки → `outputs_stage2/demo_search/`.

**Только генерация:**

```bash
python stage_2/demo_generate.py
```

PNG → `outputs_stage2/demo_generate/`.

---

## Варианты поиска

| ID | Описание | Latency (ориентир) |
|----|----------|-------------------|
| V1 | fusion text+img ANN | ~0.4 с/запрос |
| V2 | V1 + BM25 | ~2–2.5 с/запрос |
| V3 | V2 + rerank top-100 | нужен 8016 |

Веса fusion: `W_TXT=0.6`, `W_IMG=0.4`, `W_BM25=0.3` (`stage_2/config.py`).

---

## Типичные проблемы

| Симптом | Что делать |
|---------|------------|
| `[Errno 97] Address family not supported` | `EMBED_URL` на `127.0.0.1`, не `localhost` |
| `'QdrantClient' object has no attribute 'search'` | откат `qdrant-client` &lt; 1.14 или миграция на `query_points` |
| `ValidationError: metadata` при открытии Qdrant | `rm -rf stage_2/qdrant_local` и `--recreate` той же версией клиента |
| Recall везде 0, в per_query есть `error` | не поднят embedder на 8015 |
| 502 на генерации | прокси/ключ OpenRouter |

---

## См. также

- [README_dataset_ru.md](README_dataset_ru.md) — сбор данных  
- [report.md](report.md) — метрики, ошибки, планы развития
