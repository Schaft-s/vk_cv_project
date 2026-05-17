"""
Единые пути для артефактов stage_1 (EDA, таблицы, графики).
Запускать скрипты из корня репозитория.
"""
from pathlib import Path

OUTPUTS_STAGE1 = Path("outputs_stage_1")

# EDA по сырому сэмплу стикеров (HF metchee/sticker-queries)
STICKERS_EDA_DIR = OUTPUTS_STAGE1 / "stickers_eda"

# EDA по сэмплу открыток LeX-10K
POSTCARDS_EDA_DIR = OUTPUTS_STAGE1 / "postcards_eda"

# EDA по собранному collected_dataset
COLLECTED_EDA_DIR = OUTPUTS_STAGE1 / "collected"
