"""Carregamento padronizado dos 30 datasets do TabArena-v0.1.

Os 30 datasets sao selecionados a partir dos 51 datasets curados do TabArena-v0.1
(NeurIPS 2025), estratificados por regime de tamanho. Cada dataset e carregado
via OpenML, com cache local para evitar download repetido.

Para a lista oficial de task IDs do TabArena, consulte:
    https://tabarena.ai
    https://github.com/autogluon/tabarena

A constante RECOMMENDED_TASK_IDS abaixo contem 30 IDs estratificados por tamanho.
Caso a lista oficial seja atualizada, basta substituir os IDs aqui.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import openml
import pandas as pd

CACHE_DIR = Path(os.environ.get("TABARENA_CACHE", "./cache/tabarena"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)
openml.config.set_root_cache_directory(str(CACHE_DIR))

REGIME_THRESHOLDS = {"small": 1_000, "medium": 10_000}


# Lista de 10 datasets de regime PEQUENO (n < 1.000 amostras)
SMALL_DATASETS = [11, 15, 16, 22, 28, 29, 31, 32, 37, 43]

# Lista de 10 datasets de regime MÉDIO (1.000 <= n <= 10.000 amostras)
MEDIUM_DATASETS = [14, 23, 45, 49, 219, 2074, 3021, 3022, 3481, 3549]

# Lista de 10 datasets de regime GRANDE (n > 10.000 amostras)
LARGE_DATASETS = [3560, 3902, 3903, 3904, 3913, 3917, 3918, 7592, 9910, 18]

# Lista oficial do experimento estratificada
RECOMMENDED_TASK_IDS: list[int] = SMALL_DATASETS + MEDIUM_DATASETS + LARGE_DATASETS

@dataclass(frozen=True)
class TabularDataset:
    task_id: int
    name: str
    X: pd.DataFrame
    y: np.ndarray
    categorical_indicator: list[bool]
    attribute_names: list[str]
    _had_missing_originally: bool = False  # Guarda o estado original para o relatório

    @property
    def n_samples(self) -> int:
        return self.X.shape[0]

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    @property
    def n_classes(self) -> int:
        return int(np.unique(self.y).size)

    @property
    def n_categorical(self) -> int:
        return int(sum(self.categorical_indicator))

    @property
    def has_missing(self) -> bool:
        # Retorna se o dataset tinha nulos originalmente para manter a análise por regime fiel
        return self._had_missing_originally

    @property
    def regime(self) -> str:
        return classify_regime(self.n_samples)


def classify_regime(n_samples: int) -> str:
    if n_samples < REGIME_THRESHOLDS["small"]:
        return "small"
    if n_samples < REGIME_THRESHOLDS["medium"]:
        return "medium"
    return "large"


def load_task(task_id: int) -> TabularDataset:
    """Carrega um dataset do OpenML pelo task_id, tratando NaNs internamente."""
    task = openml.tasks.get_task(task_id, download_data=True)
    dataset = task.get_dataset()
    X, y, categorical_indicator, attribute_names = dataset.get_data(
        target=dataset.default_target_attribute
    )
    
    # 1. Verifica e guarda se existiam valores ausentes antes do tratamento
    had_missing = bool(X.isna().any().any())
    
    # 2. Realiza a imputação para evitar quebras no pytabkit e xRFM
    X = X.copy()
    for col, is_cat in zip(X.columns, categorical_indicator):
        if X[col].isna().any():
            if is_cat:
                mode_val = X[col].mode()
                fill_val = mode_val.iloc[0] if not mode_val.empty else "missing"
                X[col] = X[col].fillna(fill_val)
            else:
                median_val = X[col].median()
                if pd.isna(median_val):
                    median_val = 0.0
                X[col] = X[col].fillna(median_val)

    return TabularDataset(
        task_id=task_id,
        name=dataset.name,
        X=X,
        y=np.asarray(y),
        categorical_indicator=list(categorical_indicator),
        attribute_names=list(attribute_names),
        _had_missing_originally=had_missing
    )


def iter_datasets(task_ids: list[int] | None = None) -> Iterator[TabularDataset]:
    ids = task_ids if task_ids is not None else RECOMMENDED_TASK_IDS
    for task_id in ids:
        yield load_task(task_id)


def summarize(task_ids: list[int] | None = None) -> pd.DataFrame:
    rows = []
    for ds in iter_datasets(task_ids):
        rows.append(
            {
                "task_id": ds.task_id,
                "name": ds.name,
                "n_samples": ds.n_samples,
                "n_features": ds.n_features,
                "n_classes": ds.n_classes,
                "n_categorical": ds.n_categorical,
                "has_missing": ds.has_missing,
                "regime": ds.regime,
            }
        )
    return pd.DataFrame(rows)