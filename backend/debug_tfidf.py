import joblib
import os
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.abspath(os.path.join(current_dir, "app", "models", "text_clf_model.pkl"))
vectorizer_path = os.path.abspath(os.path.join(current_dir, "app", "models", "vectorizer.pkl"))

model = joblib.load(model_path)
print("Loaded model type:", type(model))

# Verify if it is a pipeline
if hasattr(model, 'steps'):
    tfidf = model.named_steps['tfidf']
    clf = model.named_steps['clf']
else:
    tfidf = joblib.load(vectorizer_path)
    clf = model

text = "it is a universal truth that Sun Rises in the East direction."
X = tfidf.transform([text])

feature_names = tfidf.get_feature_names_out()
non_zero_indices = X.nonzero()[1]

print("\nTriggered features and TF-IDF values:")
for idx in non_zero_indices:
    feature_name = feature_names[idx]
    tfidf_val = X[0, idx]
    # Check if classifier coefficient exists for this feature
    coef = clf.coef_[0, idx] if hasattr(clf, 'coef_') else None
    print(f"  Word: '{feature_name}', TF-IDF: {tfidf_val:.4f}, SVM Coef: {coef}")

# Print prediction margin
margin = clf.decision_function(X)[0] if hasattr(clf, 'decision_function') else None
print(f"\nRaw SVM decision margin: {margin}")
if hasattr(clf, 'intercept_'):
    print(f"SVM Intercept: {clf.intercept_[0]}")
