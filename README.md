# Подбор стикеров и открыток по текстовому запросу

Курсовой проект: мультимодальный поиск по базе + fallback-генерация стикера.

**Автор:** Фирсов Сергей Андреевич

---

## Быстрый старт

```bash
pip install -r requirements.txt
```

1. Собрать датасет и эмбеддинги — [README_dataset_ru.md](README_dataset_ru.md)  
2. Поднять vLLM, индекс, eval, demo — [README_retrieval_ru.md](README_retrieval_ru.md)  
3. Итоговый отчёт по ТЗ — [report.md](report.md)

---

## Структура репозитория

```
collected_dataset/     # records + raw_images (см. README_dataset_ru)
stage_1/               # сбор, EDA, embed
stage_2/               # Qdrant, поиск V1/V2/V3, eval, demo
outputs_stage_1/       # графики и таблицы EDA
outputs_stage2/        # metrics, per_query, manual_grids
report.md              # финальный отчёт
```

---

## Варианты поиска

| Вариант | Суть |
|---------|------|
| **V1** | ANN по text_embed + img_embed, fusion |
| **V2** | V1 + BM25 (основной для demo) |
| **V3** | V2 + reranker (в eval по умолчанию выключен) |

Подробности — в `report.md` и `README_retrieval_ru.md`.
