# Stage 1: датасет и подготовка данных

Как собрать `collected_dataset`, что лежит в записях и в каком порядке запускать скрипты.

---

## Источники

| Тип | Датасет | Что берём |
|-----|---------|-----------|
| Стикеры | [metchee/sticker-queries](https://huggingface.co/datasets/metchee/sticker-queries) | ~1115 шт., есть `labeled_queries` для оценки поиска |
| Открытки | [X-ART/LeX-10K](https://huggingface.co/datasets/X-ART/LeX-10K) | 2000 случайных из train, OCR + caption |

Язык разметки и запросов — **английский** (осознанное ограничение MVP).

---

## Структура `collected_dataset/`

```
collected_dataset/
  records/
    stickers/*.json      # ItemRecord
    postcards/*.json
  raw_images/
    stickers/            # gif, png, webm
    postcards/
  manifests/             # логи ошибок эмбеддинга и т.п.
```

### Поля ItemRecord (главное)

| Поле | Назначение |
|------|------------|
| `item_id`, `item_type` | `sticker:…` / `postcard:…` |
| `caption_1sent` | краткое описание сцены (VLM) |
| `ocr_text`, `has_text` | текст на картинке |
| `emotion_class` | эмоция из фиксированного списка |
| `palette_top3` | 3 доминирующих цвета (hex) |
| `embed_txt`, `embed_img` | векторы Qwen3-VL-Embedding-8B |
| `dataset_fields` | сырые поля HF (в т.ч. `labeled_queries` у стикеров) |

Эмбеддинги считаются **отдельным скриптом** после сборки JSON — так проще переиндексировать базу без пересборки caption/OCR.

---

## Порядок запуска

Из **корня репозитория**:

### 1. (Опционально) EDA по сырым HF-сэмплам

```bash
python stage_1/stage_1_stickers_eda.py
python stage_1/stage_1_postcards_eda.py
```

Артефакты: `outputs_stage_1/stickers_eda/`, `outputs_stage_1/postcards_eda/`.

### 2. Сбор unified records

```bash
python stage_1/collect_dataset_qwenvl.py
```

Нужен доступ к VLM (OpenAI-compatible API) для caption, OCR, emotion, checks. Пути и ключи — в начале `main()` в скрипте или через правки под своё окружение.

На выходе — `collected_dataset/records/` и копии картинок в `raw_images/`.

### 3. Эмбеддинги

Сначала поднять vLLM (см. [README_retrieval_ru.md](README_retrieval_ru.md)):

```bash
python stage_1/add_embeddings_qwen3_vl.py
```

По умолчанию бьёт в `http://localhost:8015/v1/embeddings`. Ошибки пишутся в `collected_dataset/manifests/embedding_errors.log`.

**Важно:** у части стикеров источник `.webm` — для них `embed_img` может отсутствовать; в поиске они идут по тексту и BM25.

### 4. EDA по собранному датасету

```bash
python stage_1/stage_1_eda_on_collected_dataset.py
```

Артефакты: `outputs_stage_1/collected/` (таблицы, графики, `summary.json`).

---

## Пути артефактов

Все отчёты stage_1 складываются под **`outputs_stage_1/`** (см. `stage_1/paths.py`):

- `stickers_eda/` — разведка StickerQueries  
- `postcards_eda/` — разведка LeX-10K  
- `collected/` — сводка по 3115 records  

Старые папки `outputs/`, `outputs_collected_eda/` в новых прогонах не используются.

---

## Зависимости

```bash
pip install -r requirements.txt
```

vLLM в requirements **нет** — ставится отдельно на машине с GPU.

---

## Дальше

Индекс и поиск — [README_retrieval_ru.md](README_retrieval_ru.md).  
Полный отчёт с обоснованием решений — [report.md](report.md).
