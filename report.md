# Итоговый отчёт

**Проект:** интеллектуальная система подбора стикеров и открыток по текстовому запросу  
**Автор:** Фирсов Сергей Андреевич

---

## 1. Постановка задачи

Нужна система, которая по **английскому текстовому запросу** возвращает **Top-K** релевантных стикеров и чат-открыток из общей базы. Учитываются и визуальная семантика, и текст на изображении (OCR). Если подходящего ничего нет — **fallback**: сгенерировать стикер и убрать фон (прозрачный PNG).

Решение строится как **индексатор + поиск**, а не как обучение одной end-to-end модели: новые картинки добавляются через единый формат записи и переиндексацию.

### Ограничения MVP

- Язык: **English** (запросы, caption, OCR).
- Без fine-tuning эмбеддера и VLM.
- Тяжёлая часть offline (caption, OCR, embed), online — embed запроса + ANN + (опционально) rerank.
- Эмбеддинги: **Qwen/Qwen3-VL-Embedding-8B** через vLLM 0.16.

---

## 2. Данные

### Источники

| Источник | Объём | Зачем |
|----------|-------|-------|
| [metchee/sticker-queries](https://huggingface.co/datasets/metchee/sticker-queries) | 1115 | стикеры + `labeled_queries` для eval |
| [X-ART/LeX-10K](https://huggingface.co/datasets/X-ART/LeX-10K) | 2000 (sample) | открытки с текстом на изображении |

**Итого в `collected_dataset`:** 3115 records (1115 stickers + 2000 postcards).

### Схема ItemRecord

Ключевые поля: `caption_1sent`, `ocr_text`, `emotion_class`, `palette_top3`, `embed_txt`, `embed_img`, `dataset_fields` (сырые HF-поля и `labeled_queries`).

Подробнее о сборке — [README_dataset_ru.md](README_dataset_ru.md).  
EDA: `outputs_stage_1/stickers_eda/`, `postcards_eda/`, `collected/` (после правки путей все скрипты пишут туда).

**Наблюдения из EDA (кратко):**

- Стикеры: разные стили → нужны мультимодальные эмбеддинги, не ручные фичи.
- Открытки: короткий OCR + длинный dataset caption → в индексе используем сжатый `caption_1sent` + OCR.
- ~309 стикеров с `.webm` без `embed_img` — в fusion только text + BM25.
- `emotion_class` и `palette_top3` уже в записях, в текущем поиске **не используются** (задел на фильтры и rerank).

---

## 3. Архитектура поиска

```mermaid
flowchart LR
  query[User query] --> embed[Embed query vLLM 8015]
  embed --> ann[Qdrant ANN text_embed + img_embed]
  ann --> fuse[Fusion W_TXT W_IMG]
  fuse --> v1[V1 top-K]
  fuse --> bm25[BM25 caption+OCR]
  bm25 --> v2[V2 hybrid]
  v2 --> rerank[V3 reranker 8016]
  rerank --> out[Top-K results]
  v2 --> out
  v1 --> out
```

### Вариант V1

1. Эмбеддинг запроса.  
2. ANN по `text_embed` и `img_embed` (cosine).  
3. Fusion: `0.6·txt + 0.4·img` (если нет img — только txt).

### Вариант V2 (основной для demo)

V1 + **BM25** по `(caption_1sent + ocr_text)`, нормализованный BM25-score с весом `W_BM25=0.3`.

### Вариант V3 (не в итоговых цифрах)

Top-100 от V2 → **Qwen3-VL-Reranker-8B** на порту 8016.

**Почему V3 не запускали в финальном прогоне:** на целевом стенде vLLM с reranker’ом вёл себя нестабильно (баги/несовместимость), времени разобраться не осталось. Локально пробовал поднять — в отчётные метрики не включено. В коде V3 есть, включается `--with-rerank` / `ENABLE_RERANK=1`.

### Fallback: генерация

OpenRouter (или прокси): `sourceful/riverflow-v2-fast-preview`, фон #00FF00 → chroma key в PIL → RGBA PNG. См. `stage_2/generate.py`, `demo_generate.py`.

---

## 4. Метрики и обоснование

| Метрика | Смысл для задачи |
|---------|------------------|
| **Recall@K** | Для запроса: попал ли **хотя бы один** id из множества релевантных в top-K |
| **MRR@10** | Насколько высоко в списке первый релевантный (важно для UX «первый результат») |

**Стикеры:** релевантные id — все стикеры с данным `labeled_queries` в разметке HF (их может быть десятки на один короткий тег вроде `sad`).

**Открытки:** proxy-eval — запрос перефразирует OCR, релевантна одна открытка. Это **не** полный продуктовый сценарий, но честнее, чем подставлять в query дословный OCR (тогда BM25 даёт завышенные 100%).

Дополнительно: **ручная Precision@10** на `manual_queries.json` — субъективная оценка без опоры на узкие лейблы.

---

## 5. Тестирование (подробно)

### 5.1. Автоматический прогон

**Команды:**

```bash
export EMBED_URL=http://127.0.0.1:8015/v1/embeddings
export QDRANT_STORAGE=stage_2/qdrant_local
python stage_2/test_queries.py
python stage_2/build_index.py --recreate   # если индекс ещё не собран
python stage_2/evaluate.py --variant all
```

**Набор:** 130 запросов (100 sticker + 30 postcard).  
Для postcard после доработки — **ручные/автоматические перефразы** OCR (2–3 слова), см. `stage_2/test_queries.py` (`paraphrase_ocr_query`, фильтр `_is_near_ocr_copy`).

**Итоговые метрики** (второй прогон, `outputs_stage2/metrics.json`):

| Метрика | V1 all | V2 all | V1 sticker | V2 sticker | V1 postcard | V2 postcard |
|---------|--------|--------|------------|------------|-------------|-------------|
| Recall@1 | 0.17 | **0.42** | 0.10 | **0.25** | 0.40 | **0.97** |
| Recall@5 | 0.35 | **0.65** | 0.28 | **0.55** | 0.57 | **0.97** |
| Recall@10 | 0.43 | **0.70** | 0.36 | **0.61** | 0.67 | **1.00** |
| MRR@10 | 0.24 | **0.51** | 0.17 | **0.37** | 0.46 | **0.97** |

**Latency (среднее):** V1 ~403 ms/query, V2 ~2370 ms/query (BM25 + доп. обращения к Qdrant за payload).

**Выводы по цифрам:**

- V2 стабильно лучше V1 на всех срезах — BM25 окупается.
- Postcard: даже с перефразами V2 сильный (BM25 + вектор), V1 заметно слабее на R@1 — без лексики сложнее.
- Sticker R@1 остаётся низким (10–25%): короткий тег vs длинный `embed_txt` из caption, плюс широкие лейблы.
- Сводная `all` тянется открытками; для стикеров смотреть отдельно `sticker_label`.

Детали по каждому запросу: `outputs_stage2/per_query_v1.json`, `per_query_v2.json` (поле `hit`, `retrieved`, `error`).

**Пример «sad» (sticker):**

- V1: top-10 без попадания в размеченные 57 id — визуально «грусть/шок», но не из GT-списка.
- V2: релевантный стикер на **2-й** позиции → Recall@5/10 = 1, Recall@1 = 0, MRR = 0.5.

### 5.2. Эволюция postcard-eval

| Версия протокола | Проблема |
|------------------|----------|
| Query = дословный OCR | Recall@10 → 100% у V2, метрика не отражает семантику |
| Query = перефраз | R@1 postcard V1 ~40%, V2 ~97% — реалистичнее, BM25 не «угадывает» строку |

В отчёт включён **второй** вариант.

### 5.3. Ручная валидация

Скрипт: `stage_2/manual_validate.py`, набор `manual_queries.json` (30 sticker + 10 postcard).

Протокол: для каждого запроса показывается сетка top-10 (V2), в терминале отмечаются **нерелевантные** ранги. Метрика: **Precision@10** = (K − число bad) / K.

Частичная сессия (11 из 40 запросов, `outputs_stage2/manual_validation.json`):

- overall Precision@10 ≈ **0.81**
- avg ~1.9 «плохих» ранга на запрос

**Что заметил при разметке (важно для планов):**

- Одни и те же стикеры **часто всплывают** в разных запросах, иногда явно не по теме — похоже на «популярные» векторные соседи или перекос базы (мемные персонажи, одинаковые стили).
- Автолейбл `labeled_queries` **уже** даёт ложные отрицания: визуально подходящий стикер не в списке relevant_ids → Recall занижен.
- Ручная метрика лучше отражает «нормально ли выдача человеку», но выборка пока неполная (`finished: false`).

### 5.4. Инфраструктурные проверки

Перед валидными метриками прошли типичные сбои (зафиксированы в README):

- embed недоступен → пустой `retrieved`, Recall 0;
- `qdrant-client` 1.18 vs 1.13 и несовместимый `qdrant_local` → пересборка индекса;
- IPv6 на `localhost` → `EMBED_URL=127.0.0.1`.

---

## 6. Анализ ошибок

| Тип | Проявление | Причина | Что делать |
|-----|------------|---------|------------|
| Короткий тег vs caption-embed | `sad`, `lol` — низкий R@1 | Запрос эмбеддится иначе, чем документ при индексации | Выровнять instruction/шаблон query; query expansion |
| Широкий GT | Много id на один тег, top визуально ок, hit=0 | Метрика по неполным лейблам | Ручная eval + расширение разметки |
| Повторы в выдаче | Один персонаж в разных запросах | Нет diversity penalty | MMR, штраф за item_id/кластер, cap на автора/пак |
| Postcard без точной фразы | V1 слабее | Нет лексического совпадения | V2/BM25 (уже помогает) |
| webm без img embed | Слабее multimodal | Нет кадра в embed_img | Извлечь кадр, пересчитать embed_img |
| V3 не в проде | — | vLLM reranker на стенде | Стабилизировать 8016, прогнать eval V3 |

---

## 7. Генерация стикера

Пайплайн: промпт с зелёным фоном → OpenRouter images API → HSV chroma key (`stage_2/generate.py`).  
На демо нужны `OPENROUTER_API_KEY` и при необходимости `OPENROUTER_BASE_URL` (прокси). Ошибка 502 — проблема прокси/upstream, не логики удаления фона.

---

## 8. Воспроизводимость

```bash
pip install -r requirements.txt

# vLLM 0.16, GPU
vllm serve Qwen/Qwen3-VL-Embedding-8B --runner pooling \
  --gpu-memory-utilization 0.90 --max-model-len 32768 \
  --mm-processor-cache-gb 0 --port 8015

export EMBED_URL=http://127.0.0.1:8015/v1/embeddings
export QDRANT_MODE=local
export QDRANT_STORAGE=stage_2/qdrant_local
export DATASET_ROOT=collected_dataset

python stage_2/build_index.py --recreate
python stage_2/test_queries.py
python stage_2/evaluate.py --variant all
python stage_2/demo_search.py --variant 2
```

Полные инструкции: [README_dataset_ru.md](README_dataset_ru.md), [README_retrieval_ru.md](README_retrieval_ru.md).

**Зависимости:** `requirements.txt` (в т.ч. `qdrant-client>=1.9.0,<1.14.0`).

---

## 9. Планы развития и TODO

1. **Диверсификация выдачи** — при ручной проверке одни картинки слишком часто в top и мешают по смыслу; добавить MMR / штраф за повтор `item_id` / кластеризацию по embed.
2. **Использовать `emotion_class` и `palette_top3`** — фильтр или буст в fusion («sad» → sadness, тёплые тона и т.д.).
3. **Выровнять embed запроса** с `embed_txt` документа (тот же instruction, что в stage_1).
4. **V3 reranker** — после стабильного vLLM на 8016; сравнить MRR@10 со V2.
5. **Кадры из webm** — досчитать `embed_img` для ~309 стикеров.
6. **Расширить ручную валидацию** — дойти до 40/40 запросов, зафиксировать Precision@10 по типам.
7. **NDCG / человеческая оценка** — если понадобится ранжирование внутри top-K, а не бинарный hit.

---

## 10. Демо (до 15 минут)

1. Постановка и схема ItemRecord (1–2 мин).  
2. Показать `demo_search.py`: запросы `sad`, `keep calm`, открытка-подобный текст (2–3 мин).  
3. Таблица метрик V1 vs V2, объяснить postcard-перефраз (2 мин).  
4. Один кейс из `manual_grids` — повторяющийся стикер / ложный miss по лейблу (1–2 мин).  
5. `demo_generate.py` или заготовленный PNG (1 мин).  
6. Слабые стороны: sticker R@1, V3 не в проде, TODO по diversity (1–2 мин).  
7. Вопросы.

---

## 11. Использованные инструменты

- **Данные:** Hugging Face `metchee/sticker-queries`, `X-ART/LeX-10K`
- **VLM:** для caption/OCR/emotion при сборке (OpenAI-compatible API в `collect_dataset_qwenvl.py`)
- **Эмбеддинги:** Qwen/Qwen3-VL-Embedding-8B, vLLM 0.16, port 8015
- **Поиск:** qdrant-client (embedded local), rank-bm25
- **Генерация:** OpenRouter / прокси, модель `sourceful/riverflow-v2-fast-preview`
- **Код:** Python 3.10, httpx, Pillow, matplotlib

---

*Черновик этапа 1 с EDA по сырым сэмплам: `stage_1/report.md` (пути графиков обновлены под `outputs_stage_1/`).*
