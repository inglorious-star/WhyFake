import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("MODEL TRAINING - ABLATED v2 (ALL Reuters mentions removed)")
print("="*70)

print("\n[1/6] Loading ablated v2 preprocessed data...")
df = pd.read_csv('../data/preprocessed_data_ablated_v2.csv')

before_count = len(df)
df = df.dropna(subset=['cleaned_text'])
after_count = len(df)
print(f"Dropped {before_count - after_count} rows with empty/NaN cleaned_text")

X = df['cleaned_text']
y = df['label']
print(f"Dataset size: {len(df)}")

print("\n[2/6] Splitting data (80% train, 20% test)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

print("\n[3/6] Creating TF-IDF features...")
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=5,
    max_df=0.8
)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)
print(f"Feature matrix shape: {X_train_tfidf.shape}")

print("\n[4/6] Training models...")

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, n_jobs=1),
    'Naive Bayes': MultinomialNB(),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1)
}

results = {}
best_model = None
best_score = 0
best_name = None

for model_name, model in models.items():
    print(f"  Training {model_name}...")
    try:
        model.fit(X_train_tfidf, y_train)
        print(f"    -> fit() completed")

        y_pred_test = model.predict(X_test_tfidf)
        print(f"    -> predict() completed")

        test_acc = accuracy_score(y_test, y_pred_test)
        precision = precision_score(y_test, y_pred_test)
        recall = recall_score(y_test, y_pred_test)
        f1 = f1_score(y_test, y_pred_test)

        results[model_name] = {
            'model': model, 'test_acc': test_acc,
            'precision': precision, 'recall': recall, 'f1': f1
        }
        print(f"    -> {model_name}: F1={f1:.4f}")

        if f1 > best_score:
            best_score = f1
            best_model = model
            best_name = model_name

    except Exception as e:
        import traceback
        print(f"    !!! ERROR training {model_name}: {e}")
        traceback.print_exc()

print("\n[5/6] ABLATED v2 Model Comparison:")
print("-" * 70)
print(f"{'Model':<25} {'Test Acc':<12} {'Precision':<12} {'F1-Score':<12}")
print("-" * 70)
for name, metrics in results.items():
    print(f"{name:<25} {metrics['test_acc']*100:>10.2f}% {metrics['precision']*100:>10.2f}% {metrics['f1']*100:>10.2f}%")
print("-" * 70)

if best_name:
    print(f"\nBest ablated v2 model: {best_name}  |  F1-Score: {best_score*100:.2f}%")
else:
    print("\nNo model completed successfully - check errors above.")

print("\n[6/6] Saving ablated v2 model...")
if best_model is not None:
    with open('../models/best_model_ablated_v2.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    with open('../models/vectorizer_ablated_v2.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    print("Saved successfully.")
else:
    print("Skipped saving - no successful model.")

print("\n" + "="*70)
print("ABLATED v2 TRAINING COMPLETE!")
print("Compare: Original vs. v1 (dateline only) vs. v2 (all Reuters mentions)")
print("="*70)