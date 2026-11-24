import pickle
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # goes up to fake_news_detection/

model_path = os.path.join(BASE_DIR, 'models', 'best_model.pkl')
vectorizer_path = os.path.join(BASE_DIR, 'models', 'vectorizer.pkl')

print(f"Looking for model at: {model_path}")
print(f"Looking for vectorizer at: {vectorizer_path}")

with open(model_path, 'rb') as f:
    model = pickle.load(f)
print(f"✓ Model loaded: {type(model).__name__}")

with open(vectorizer_path, 'rb') as f:
    vectorizer = pickle.load(f)
print(f"✓ Vectorizer loaded: {type(vectorizer).__name__}")
print(f"✓ Vectorizer vocabulary size: {len(vectorizer.vocabulary_)}")

# Quick test prediction
test_text = "the government announced new economic policy today"
tfidf = vectorizer.transform([test_text])
pred = model.predict(tfidf)
proba = model.predict_proba(tfidf)
print(f"\nTest prediction on sample text:")
print(f"  Prediction: {'Real' if pred[0]==1 else 'Fake'}")
print(f"  Probabilities: Fake={proba[0][0]:.3f}, Real={proba[0][1]:.3f}")