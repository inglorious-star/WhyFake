import pandas as pd
import numpy as np
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk

nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

print("="*70)
print("DATA PREPROCESSING (ABLATED v2 — ALL Reuters mentions removed)")
print("="*70)

print("\n[1/6] Loading data...")
fake_df = pd.read_csv('../data/Fake.csv')
true_df = pd.read_csv('../data/True.csv')

fake_df['label'] = 0
true_df['label'] = 1

# ---- THE ABLATION (v2): strip the dateline AND every other "Reuters" mention ----
print("\n[2/6] Stripping ALL Reuters references from real articles...")
dateline_pattern = re.compile(r'^[A-Z][A-Za-z\s]*\(Reuters\)\s*-\s*')
reuters_word_pattern = re.compile(r'\bReuters\b', flags=re.IGNORECASE)

before_sample = true_df['text'].iloc[0][:80]

def strip_all_reuters(t):
    t = str(t)
    t = dateline_pattern.sub('', t, count=1)      # remove opening dateline
    t = reuters_word_pattern.sub('', t)           # remove every other "Reuters"/"reuters" mention
    t = re.sub(r'\s+', ' ', t).strip()            # clean up any double-spaces left behind
    return t

true_df['text'] = true_df['text'].apply(strip_all_reuters)
after_sample = true_df['text'].iloc[0][:80]

print(f"  Before: {before_sample}...")
print(f"  After:  {after_sample}...")

# Sanity check: confirm no "reuters" survives anywhere in the real articles
remaining = true_df['text'].apply(lambda t: bool(reuters_word_pattern.search(str(t)))).sum()
print(f"  Remaining 'Reuters' mentions after stripping: {remaining} (should be 0)")

# Combine
df = pd.concat([fake_df, true_df], axis=0)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
print(f"\n[3/6] Combined dataset: {len(df)} articles")

print("\n[4/6] Combining title and text...")
df['combined_text'] = df['title'] + ' ' + df['text']

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words and len(word) > 2]
    return ' '.join(tokens)

print("\n[5/6] Preprocessing text (this takes 3-5 minutes)...")
df['cleaned_text'] = df['combined_text'].apply(preprocess_text)

print("\n[6/6] Saving ablated v2 preprocessed data...")
df.to_csv('../data/preprocessed_data_ablated_v2.csv', index=False)

print("\n" + "="*70)
print("ABLATED v2 PREPROCESSING COMPLETE!")
print("Saved to: data/preprocessed_data_ablated_v2.csv")
print("="*70)