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
print("MODEL TRAINING - FAKE NEWS DETECTION")
print("="*70)

# Step 1: Load preprocessed data
print("\n[1/6] Loading preprocessed data...")
df = pd.read_csv('../data/preprocessed_data.csv')

# Step 2: Clean data - remove empty or NaN values
print("[2/6] Cleaning data (removing empty values)...")
df = df.dropna(subset=['cleaned_text'])  # Remove NaN values
df = df[df['cleaned_text'].str.strip() != '']  # Remove empty strings
df = df.reset_index(drop=True)

X = df['cleaned_text']
y = df['label']
print(f"Dataset size after cleaning: {len(df)}")

# Step 3: Split data
print("\n[3/6] Splitting data (80% train, 20% test)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42,
    stratify=y
)
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# Step 4: Create TF-IDF features
print("\n[4/6] Creating TF-IDF features...")
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=5,
    max_df=0.8
)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)
print(f"Feature matrix shape: {X_train_tfidf.shape}")
print(f"Number of features: {X_train_tfidf.shape[1]}")

# Step 5: Train models
print("\n[5/6] Training models...")
print("  (This takes 2-5 minutes depending on your computer)")

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1),
    'Naive Bayes': MultinomialNB(),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
}

results = {}
best_model = None
best_score = 0
best_name = None

for model_name, model in models.items():
    print(f"\n  Training {model_name}...", end=' ', flush=True)
    
    # Train
    model.fit(X_train_tfidf, y_train)
    
    # Predict
    y_pred_train = model.predict(X_train_tfidf)
    y_pred_test = model.predict(X_test_tfidf)
    
    # Evaluate
    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred_test)
    precision = precision_score(y_test, y_pred_test)
    recall = recall_score(y_test, y_pred_test)
    f1 = f1_score(y_test, y_pred_test)
    
    results[model_name] = {
        'model': model,
        'train_acc': train_acc,
        'test_acc': test_acc,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }
    
    print(f"F1={f1:.4f}")
    
    if f1 > best_score:
        best_score = f1
        best_model = model
        best_name = model_name

# Step 6: Compare results
print("\n[6/6] Model Comparison:")
print("-" * 70)
print(f"{'Model':<25} {'Test Acc':<12} {'Precision':<12} {'F1-Score':<12}")
print("-" * 70)
for name, metrics in results.items():
    print(f"{name:<25} {metrics['test_acc']*100:>10.2f}% {metrics['precision']*100:>10.2f}% {metrics['f1']*100:>10.2f}%")
print("-" * 70)

# Save best model
print(f"\nBest model: {best_name}")
print(f"F1-Score: {best_score*100:.2f}%")

print("\nSaving best model and vectorizer...")
with open('../models/best_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

with open('../models/vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

print("\n" + "="*70)
print("TRAINING COMPLETE!")
print("Files saved:")
print("  ✓ models/best_model.pkl")
print("  ✓ models/vectorizer.pkl")
print("="*70)