from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np

class SentenceTransformerExtractor(BaseEstimator, TransformerMixin):
    """
    Custom scikit-learn transformer that computes dense semantic sentence
    embeddings using sentence-transformers (all-MiniLM-L6-v2).
    Uses __getstate__ and __setstate__ to avoid pickling massive model weights,
    ensuring our saved model pickle remains lightweight and highly portable.
    """
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model_name = model_name
        self._model = None

    def __getstate__(self):
        # Exclude the heavy model object from being pickled
        state = self.__dict__.copy()
        state['_model'] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # Compute embeddings asynchronously or synchronously via sentence-transformers
        embeddings = self.model.encode(X, show_progress_bar=False, convert_to_numpy=True)
        return embeddings


class FactContradictionExtractor(BaseEstimator, TransformerMixin):
    """
    Custom scikit-learn transformer that extracts explicit factual/NLI-style features
    by running claims through our existing rule-based factual plausibility
    and contradiction engines.
    """
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # Local import to prevent circular dependency
        from app.services.factual_verifier import compute_plausibility_score, detect_contradiction
        
        features = []
        for text in X:
            p_res = compute_plausibility_score(text)
            c_res = detect_contradiction(text)
            
            plausibility = p_res.get("plausibility_score", 75) / 100.0
            is_impossible = 1.0 if p_res.get("is_impossible_claim", False) else 0.0
            contradiction = 1.0 if c_res.get("contradiction_flag", False) else 0.0
            
            # Entailment: high plausibility + zero contradictions
            entailment = plausibility if contradiction == 0.0 else 0.0
            # Neutral: neither completely impossible nor flat-out contradicting
            neutral = max(0.0, 1.0 - (is_impossible + contradiction))
            
            features.append([plausibility, is_impossible, contradiction, entailment, neutral])
            
        return np.array(features)
