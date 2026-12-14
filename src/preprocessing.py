"""
Módulo de preprocesamiento, ingeniería de características y transformadores
no supervisados para el challenge Spaceship Titanic.

Todas las transformaciones con ajuste estadístico (imputadores, escaladores,
K-Means, Isolation Forest) se encapsulan en transformadores compatibles con
scikit-learn Pipeline para evitar fuga de datos (data leakage) en validación cruzada.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

RANDOM_STATE = 42
SPEND_COLS = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]


def parse_and_engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica descomposición determinista de variables compuestas, imputación lógica
    basada en reglas de dominio (sin usar la variable objetivo) e ingeniería de
    características fila-a-fila y por grupo de viaje.
    """
    out = df.copy()

    # 1. Descomposición de PassengerId -> Group, GroupSize, IsAlone
    out["Group"] = out["PassengerId"].str.split("_").str[0]
    group_sizes = out.groupby("Group")["PassengerId"].transform("count")
    out["GroupSize"] = group_sizes.astype(int)
    out["IsAlone"] = (out["GroupSize"] == 1).astype(int)

    # 2. Descomposición de Cabin (Deck/Num/Side)
    cabin_parts = out["Cabin"].str.split("/", expand=True)
    out["Deck"] = cabin_parts[0]
    out["CabinNum"] = pd.to_numeric(cabin_parts[1], errors="coerce")
    out["Side"] = cabin_parts[2]

    # 3. Descomposición de Name -> LastName y FamilySize
    out["LastName"] = out["Name"].dropna().str.split().str[-1]
    out["LastName"] = out["LastName"].reindex(out.index)
    family_sizes = out.groupby("LastName")["PassengerId"].transform("count")
    out["FamilySize"] = family_sizes.fillna(1).astype(int)

    # 4. Imputación por grupo (solo usa información estructural del mismo grupo)
    for col in ["HomePlanet", "Deck", "Side", "Destination", "LastName"]:
        group_mode = out.groupby("Group")[col].transform(
            lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan
        )
        out[col] = out[col].fillna(group_mode)

    # Reglas estructurales verificadas en EDA:
    # Deck A, B, C, T pertenecen exclusivamente a Europa; Deck G a Earth
    out.loc[out["HomePlanet"].isna() & out["Deck"].isin(["A", "B", "C", "T"]), "HomePlanet"] = "Europa"
    out.loc[out["HomePlanet"].isna() & (out["Deck"] == "G"), "HomePlanet"] = "Earth"

    # 5. Reglas de consistencia CryoSleep <-> Gastos <-> Edad
    # Conversión segura de booleanos con nulos
    cryo = out["CryoSleep"].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
    vip = out["VIP"].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})

    # Si está en CryoSleep o es menor de 13 años, sus gastos nulos son 0
    zero_spend_mask = (cryo == 1.0) | (out["Age"] < 13)
    for col in SPEND_COLS:
        out.loc[zero_spend_mask & out[col].isna(), col] = 0.0

    # Si tiene algún gasto positivo, NO puede estar en CryoSleep
    partial_spend = out[SPEND_COLS].fillna(0.0).sum(axis=1)
    cryo = cryo.where(~(cryo.isna() & (partial_spend > 0)), 0.0)

    # Si no tiene gastos y todos los gastos son conocidos y 0 (y >= 13), probable CryoSleep
    all_spend_known = out[SPEND_COLS].notna().all(axis=1)
    cryo = cryo.where(~(cryo.isna() & all_spend_known & (partial_spend == 0) & (out["Age"].fillna(20) >= 13)), 1.0)

    # Menores de 18 o residentes de Earth nunca son VIP en el dataset
    vip = vip.where(~(vip.isna() & ((out["Age"] < 18) | (out["HomePlanet"] == "Earth") | (cryo == 1.0))), 0.0)

    out["CryoSleep_num"] = cryo
    out["VIP_num"] = vip

    # 6. Características agregadas de gasto
    spend_filled = out[SPEND_COLS].fillna(0.0)
    out["TotalSpend"] = spend_filled.sum(axis=1)
    out["HasSpent"] = (out["TotalSpend"] > 0).astype(int)
    out["LuxurySpend"] = spend_filled[["RoomService", "Spa", "VRDeck"]].sum(axis=1)
    out["BasicSpend"] = spend_filled[["FoodCourt", "ShoppingMall"]].sum(axis=1)
    out["LuxuryRatio"] = np.where(
        out["TotalSpend"] > 0, out["LuxurySpend"] / out["TotalSpend"], 0.0
    )
    out["NumActiveAmenities"] = (spend_filled > 0).sum(axis=1)

    # Transformación logarítmica para reducir asimetría fuerte
    for col in SPEND_COLS + ["TotalSpend", "LuxurySpend", "BasicSpend"]:
        out[f"Log_{col}"] = np.log1p(spend_filled[col] if col in SPEND_COLS else out[col])

    # 7. Variables de edad y posición en cabina
    out["IsChild"] = (out["Age"] < 13).astype(float)
    out.loc[out["Age"].isna(), "IsChild"] = np.nan
    out["CabinRegion"] = pd.cut(
        out["CabinNum"],
        bins=[-1, 300, 600, 900, 1200, 1500, 2000],
        labels=["R1", "R2", "R3", "R4", "R5", "R6"],
    ).astype("object")
    out.loc[out["CabinNum"].isna(), "CabinRegion"] = np.nan

    return out


NUM_FEATURES_RAW = ["Age"] + SPEND_COLS
CAT_FEATURES_RAW = ["HomePlanet", "CryoSleep", "Destination", "VIP"]

NUM_FEATURES_FE = [
    "Age",
    "CryoSleep_num",
    "VIP_num",
    "GroupSize",
    "IsAlone",
    "FamilySize",
    "CabinNum",
    "HasSpent",
    "LuxuryRatio",
    "NumActiveAmenities",
    "IsChild",
    "Log_RoomService",
    "Log_FoodCourt",
    "Log_ShoppingMall",
    "Log_Spa",
    "Log_VRDeck",
    "Log_TotalSpend",
    "Log_LuxurySpend",
    "Log_BasicSpend",
]

CAT_FEATURES_FE = ["HomePlanet", "Destination", "Deck", "Side", "CabinRegion"]


class UnsupervisedFeatureAdder(BaseEstimator, TransformerMixin):
    """
    Transformador sin fuga de datos que aprende estructura no supervisada
    (K-Means + Isolation Forest) sobre variables numéricas escaladas en cada
    fold de entrenamiento y añade:
      - Distancias a los k centroides de K-Means (representación continua)
      - Puntuación de anomalía de Isolation Forest
    """

    def __init__(self, n_clusters: int = 5, contamination: float = 0.05, random_state: int = RANDOM_STATE):
        self.n_clusters = n_clusters
        self.contamination = contamination
        self.random_state = random_state

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=float)
        self.kmeans_ = KMeans(
            n_clusters=self.n_clusters,
            n_init=5,
            random_state=self.random_state,
        ).fit(X_arr)
        self.isoforest_ = IsolationForest(
            n_estimators=50,
            contamination=self.contamination,
            random_state=self.random_state,
        ).fit(X_arr)
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=float)
        dists = self.kmeans_.transform(X_arr)
        anom_score = self.isoforest_.decision_function(X_arr).reshape(-1, 1)
        return np.hstack([X_arr, dists, anom_score])


def build_raw_preprocessor() -> ColumnTransformer:
    """Preprocesador mínimo para el modelo baseline sobre variables crudas."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUM_FEATURES_RAW),
        ("cat", cat_pipe, CAT_FEATURES_RAW),
    ])


def build_fe_preprocessor(add_unsupervised: bool = False, n_clusters: int = 5) -> ColumnTransformer:
    """Preprocesador completo sobre variables ingenierizadas (con opción no supervisada)."""
    num_steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ]
    if add_unsupervised:
        num_steps.append(("unsup", UnsupervisedFeatureAdder(n_clusters=n_clusters, random_state=RANDOM_STATE)))

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUM_FEATURES_FE),
        ("cat", cat_pipe, CAT_FEATURES_FE),
    ])
