"""Placeholder do modelo principal do grupo.

Cada grupo deve substituir `build_group_model` pelo wrapper sklearn-compativel
do modelo atribuido. Exemplos comentados para os 10 modelos abaixo.

Padrao esperado: a funcao retorna um estimador com .fit(X, y) e .predict_proba(X).
Se o modelo nao tem API sklearn, envolva em sklearn.base.BaseEstimator.
"""

from __future__ import annotations



import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xrfm import xRFM


class xRFMWrapper(BaseEstimator, ClassifierMixin):
    """
    Wrapper que adiciona tratamento de dados categóricos e valores ausentes ao xRFM,
    tornando-o totalmente compatível com o ecossistema scikit-learn e o TabArena.
    """
    def __init__(self, random_state: int = 42, val_size: float = 0.1, **kwargs):
        self.random_state = random_state
        self.val_size = val_size
        self.kwargs = kwargs
        self.model = xRFM(random_state=random_state, **kwargs)
        self.preprocessor = None
        self.classes_ = None

    def _build_preprocessor(self, X):
        """Identifica os tipos de colunas e cria o fluxo de tratamento."""
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        # Separa colunas por tipo para aplicar o tratamento correto
        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

        # Tratamento para números: preenche vazios com a mediana
        num_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median'))
        ])

        # Tratamento para textos: preenche vazios e transforma em colunas numéricas (0 e 1)
        cat_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])

        # Junta os dois fluxos em um único transformador
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', num_transformer, num_cols),
                ('cat', cat_transformer, cat_cols)
            ],
            remainder='passthrough'
        )
        return preprocessor

    def fit(self, X, y):
        # Mapeia as classes originais para números sequenciais (0, 1, 2...)
        self.classes_, y_encoded = np.unique(y, return_inverse=True)

        # Ajusta e transforma os dados de entrada para o formato numérico limpo
        self.preprocessor = self._build_preprocessor(X)
        X_processed = self.preprocessor.fit_transform(X)
        
        # Converte para float32 para garantir compatibilidade com PyTorch do xRFM
        X_processed = X_processed.astype(np.float32)

        # Separa a validação interna obrigatória exigida pelo xRFM
        X_t, X_v, y_t, y_v = train_test_split(
            X_processed, y_encoded, 
            test_size=self.val_size, 
            random_state=self.random_state, 
            stratify=y_encoded
        )

        # Treina o modelo xRFM
        self.model.fit(X_t, y_t, X_val=X_v, y_val=y_v, X_test=X_v, y_test=y_v)
        return self

    def predict_proba(self, X):
        # Aplica o mesmo pré-processamento nos dados de teste/validação
        X_processed = self.preprocessor.transform(X).astype(np.float32)
        return self.model.predict_proba(X_processed)

    def predict(self, X):
        probas = self.predict_proba(X)
        return self.classes_[np.argmax(probas, axis=1)]


def build_group_model(seed: int = 42):
    """
    Inicializa o modelo Recursive Feature Machine (xRFM) do grupo.
    
    A seed é repassada como random_state para garantir que a amostragem interna 
    e os sorteios do modelo sejam 100% reprodutíveis em cada execução.
    
    """

   ## Exemplos (descomente o que se aplicar ao seu grupo):

    # 1) TabPFN-2.5
    # from tabpfn import TabPFNClassifier
    # return TabPFNClassifier(random_state=seed, device='auto')

    # 2) TabICL v2
    # from tabicl import TabICLClassifier
    # return TabICLClassifier(random_state=seed)

    # 3) TabM (via pytabkit)
    # from pytabkit import TabM_Classifier
    # return TabM_Classifier(random_state=seed, n_jobs=-1)

    # 4) ModernNCA (via TALENT toolkit)
    # consultar https://github.com/LAMDA-Tabular/TALENT para wrapper

    # 5) RealMLP
    # from pytabkit import RealMLP_TD_S_Classifier
    # return RealMLP_TD_S_Classifier(random_state=seed)

    # 6) xRFM
    # from xrfm import xRFMClassifier
    return xRFMWrapper(random_state=seed)

    # 7) Mambular
    # from deeptab import MambularClassifier
    # return MambularClassifier(random_state=seed)

    # 8) FT-Transformer
    # from pytabkit import FTT_TD_Classifier
    # return FTT_TD_Classifier(random_state=seed)

    # 9) EBM
    # from interpret.glassbox import ExplainableBoostingClassifier
    # return ExplainableBoostingClassifier(random_state=seed)

    # 10) Trompt (via pytorch-frame)
    # consultar https://github.com/pyg-team/pytorch-frame/blob/master/examples/trompt.py

    raise NotImplementedError(
        "Implemente o modelo do seu grupo em src/models/group_model.py"
    )
