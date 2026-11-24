import pickle
import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

with open(os.path.join(BASE_DIR, 'models', 'best_model_ablated_v2.pkl'), 'rb') as f:
    model = pickle.load(f)
with open(os.path.join(BASE_DIR, 'models', 'vectorizer_ablated_v2.pkl'), 'rb') as f:
    vectorizer = pickle.load(f)

feature_names = np.array(vectorizer.get_feature_names_out())
importances = model.feature_importances_

top_n = 30
top_indices = np.argsort(importances)[::-1][:top_n]

print("="*60)
print(f"TOP {top_n} FEATURES — ABLATED v2 MODEL (all Reuters mentions removed)")
print("="*60)
for rank, idx in enumerate(top_indices, 1):
    print(f"{rank:>2}. {feature_names[idx]:<25} importance={importances[idx]:.5f}")

print("\n" + "="*60)
print("CHECKING FOR RESIDUAL SOURCE/STYLE TOKENS")
print("="*60)
suspect_terms = ['reuters', 'said', 'washington', 'york', 'minister', 'president']
for term in suspect_terms:
    matches = [i for i, name in enumerate(feature_names) if term in name]
    for i in matches:
        rank_position = np.where(np.argsort(importances)[::-1] == i)[0][0] + 1
        print(f"'{feature_names[i]}': importance={importances[i]:.5f}, rank={rank_position} of {len(feature_names)}")