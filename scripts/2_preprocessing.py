import pandas as pd
import numpy as np
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk

# Download data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

print("="*70)
print("DATA PREPROCESSING")
print("="*70)

# Load data
print("\n[1/5] Loading data...")
fake_df = pd.read_csv('../data/Fake.csv')
true_df = pd.read_csv('../data/True.csv')

# Add labels
fake_df['label'] = 0  # 0 = Fake
true_df['label'] = 1  # 1 = Real

# Combine
df = pd.concat([fake_df, true_df], axis=0)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Combined dataset: {len(df)} articles")

# Combine title and text
print("\n[2/5] Combining title and text...")
df['combined_text'] = df['title'] + ' ' + df['text']

# Define preprocessing function
def preprocess_text(text):
    # Step 1: Lowercase
    text = text.lower()
    
    # Step 2: Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)
    
    # Step 3: Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Step 4: Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Step 5: Tokenize
    tokens = word_tokenize(text)
    
    # Step 6: Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words and len(word) > 2]
    
    # Step 7: Join back
    return ' '.join(tokens)

# Apply preprocessing
print("\n[3/5] Preprocessing text (this takes 3-5 minutes)...")
df['cleaned_text'] = df['combined_text'].apply(preprocess_text)

# Show before/after
print("\n[4/5] Before & After Examples:")
for i in range(2):
    print(f"\nExample {i+1}:")
    print(f"Before: {df['combined_text'].iloc[i][:150]}...")
    print(f"After:  {df['cleaned_text'].iloc[i][:150]}...")

# Save
print("\n[5/5] Saving preprocessed data...")
df.to_csv('../data/preprocessed_data.csv', index=False)

print("\n" + "="*70)
print("PREPROCESSING COMPLETE!")
print(f"Saved to: data/preprocessed_data.csv")
print("="*70)

# Statistics
print(f"\nFinal stats:")
print(f"Total articles: {len(df)}")
print(f"Fake: {(df['label']==0).sum()}")
print(f"Real: {(df['label']==1).sum()}")
print(f"Average words per article: {df['cleaned_text'].str.split().str.len().mean():.0f}")