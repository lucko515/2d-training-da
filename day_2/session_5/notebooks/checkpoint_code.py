"""
================================================================================
CHECKPOINT CODE: Help for Struggling Participants
================================================================================

⚠️ FACILITATOR ONLY

This file contains pre-written code segments to help participants who fall behind.
Give them ONE checkpoint at a time, not the whole file!

USAGE:
- If someone is stuck at 4:03 → Give CHECKPOINT_1
- If someone is stuck at 4:20 → Give CHECKPOINT_2
- If someone is stuck at 4:35 → Give CHECKPOINT_3

================================================================================
"""


# ==============================================================================
# CHECKPOINT 1: DATA LOADING & EDA (Give at 4:03 if stuck)
# ==============================================================================

CHECKPOINT_1 = '''
# ═══════════════════════════════════════════════════════════════════════════
# CHECKPOINT 1: DATA LOADING & EDA - Copy this if you're stuck!
# ═══════════════════════════════════════════════════════════════════════════

# Load data
df = pd.read_csv('../data/twitter_airline_sentiment.csv')
print(f"✅ Loaded {len(df)} tweets")

# Show columns
print(f"\\nColumns: {list(df.columns)}")

# Sentiment distribution
print("\\n📊 Sentiment Distribution:")
sentiment_counts = df['airline_sentiment'].value_counts()
sentiment_pct = df['airline_sentiment'].value_counts(normalize=True) * 100

for sentiment in ['negative', 'neutral', 'positive']:
    count = sentiment_counts.get(sentiment, 0)
    pct = sentiment_pct.get(sentiment, 0)
    print(f"   {sentiment:10}: {count:3} ({pct:5.1f}%)")

# Sentiment by airline
print("\\n✈️ Airlines in dataset:")
print(df['airline'].value_counts())

# Sample tweets
print("\\n📝 Sample tweets:")
for sentiment in ['positive', 'negative', 'neutral']:
    sample = df[df['airline_sentiment'] == sentiment]['text'].iloc[0]
    print(f"   {sentiment.upper()}: {sample[:60]}...")

print("\\n✅ EDA Complete! Move to Milestone 2.")
'''


# ==============================================================================
# CHECKPOINT 2: ML MODEL (Give at 4:20 if stuck)
# ==============================================================================

CHECKPOINT_2 = '''
# ═══════════════════════════════════════════════════════════════════════════
# CHECKPOINT 2: ML MODEL - Copy this if you're stuck!
# ═══════════════════════════════════════════════════════════════════════════

# Prepare features and target
X = df['text']
y = df['airline_sentiment']

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

# Train-test split with stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"\\nTrain: {len(X_train)}, Test: {len(X_test)}")

# Build pipeline
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words='english'
    )),
    ('classifier', LogisticRegression(
        class_weight='balanced',
        max_iter=1000,
        random_state=42
    ))
])

# Train
print("\\n⏳ Training model...")
pipeline.fit(X_train, y_train)
print("✅ Model trained!")

# Evaluate
y_pred = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\\n🎯 Accuracy: {accuracy:.1%}")
print("\\n📊 Classification Report:")
print(classification_report(y_test, y_pred))

print("\\n✅ Model Complete! Move to Milestone 3.")
'''


# ==============================================================================
# CHECKPOINT 3: VISUALIZATIONS (Give at 4:35 if stuck)
# ==============================================================================

CHECKPOINT_3 = '''
# ═══════════════════════════════════════════════════════════════════════════
# CHECKPOINT 3: VISUALIZATIONS - Copy this if you're stuck!
# ═══════════════════════════════════════════════════════════════════════════

# VISUALIZATION 1: Sentiment Distribution
fig, ax = plt.subplots(figsize=(10, 6))

colors = {'negative': '#E74C3C', 'neutral': '#F39C12', 'positive': '#27AE60'}
sentiment_counts = df['airline_sentiment'].value_counts()
sentiment_order = ['negative', 'neutral', 'positive']
counts = [sentiment_counts.get(s, 0) for s in sentiment_order]

bars = ax.bar(sentiment_order, counts, 
              color=[colors[s] for s in sentiment_order],
              edgecolor='white')

# Add labels
total = sum(counts)
for bar, count in zip(bars, counts):
    pct = count / total * 100
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
            f'{count}\\n({pct:.1f}%)', ha='center', fontweight='bold')

ax.set_title('Sentiment Distribution', fontsize=14, fontweight='bold')
ax.set_xlabel('Sentiment')
ax.set_ylabel('Count')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('viz1_sentiment_distribution.png', dpi=300)
plt.close()
print("✅ Saved: viz1_sentiment_distribution.png")


# VISUALIZATION 2: Sentiment by Airline
fig, ax = plt.subplots(figsize=(12, 6))

sentiment_by_airline = pd.crosstab(
    df['airline'], 
    df['airline_sentiment'], 
    normalize='index'
) * 100

sentiment_by_airline[['negative', 'neutral', 'positive']].plot(
    kind='bar', 
    ax=ax,
    color=['#E74C3C', '#F39C12', '#27AE60'],
    width=0.8,
    edgecolor='white'
)

ax.set_title('Sentiment by Airline (%)', fontsize=14, fontweight='bold')
ax.set_xlabel('Airline')
ax.set_ylabel('Percentage')
ax.legend(title='Sentiment')
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('viz2_sentiment_by_airline.png', dpi=300)
plt.close()
print("✅ Saved: viz2_sentiment_by_airline.png")

print("\\n✅ Visualizations Complete!")
'''


# ==============================================================================
# EXECUTIVE SUMMARY PROMPT (Give to anyone who asks)
# ==============================================================================

EXECUTIVE_SUMMARY_PROMPT = '''
# ═══════════════════════════════════════════════════════════════════════════
# EXECUTIVE SUMMARY PROMPT - Use this with ChatGPT!
# ═══════════════════════════════════════════════════════════════════════════

"""
Based on these airline sentiment analysis results:

DATA:
- Total tweets analyzed: {total}
- Sentiment breakdown: Negative {neg}%, Neutral {neu}%, Positive {pos}%

AIRLINE ANALYSIS:
- Worst airline: {worst} ({worst_pct}% negative)
- Best airline: {best} ({best_pct}% positive)

MODEL:
- Algorithm: TF-IDF + Logistic Regression
- Accuracy: {accuracy}%

Write a 3-paragraph executive summary for airline leadership.

Include:
1. Key findings (overall sentiment landscape)
2. Business impact (what this means for the brand)
3. Three specific, actionable recommendations

Tone: Professional but direct
Use specific numbers from the data
Length: ~250 words
"""

# Fill in the blanks with your actual numbers!
'''


# ==============================================================================
# QUICK IMPORTS (For anyone who forgot)
# ==============================================================================

QUICK_IMPORTS = '''
# ═══════════════════════════════════════════════════════════════════════════
# QUICK IMPORTS - Copy at the top of your notebook
# ═══════════════════════════════════════════════════════════════════════════

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
'''


# ==============================================================================
# PRINT AVAILABLE CHECKPOINTS
# ==============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("CHECKPOINT CODE - AVAILABLE HELPERS")
    print("=" * 70)
    print("""
Available checkpoints:

1. CHECKPOINT_1 
   → Data Loading & EDA
   → Give at 4:03 if stuck on Milestone 1

2. CHECKPOINT_2 
   → ML Model (train/test split, pipeline, training)
   → Give at 4:20 if stuck on Milestone 2

3. CHECKPOINT_3 
   → Visualizations (2 charts)
   → Give at 4:35 if stuck on Milestone 3

4. EXECUTIVE_SUMMARY_PROMPT
   → ChatGPT prompt template
   → Give to anyone who asks

5. QUICK_IMPORTS
   → All imports needed
   → Give to anyone with import errors

HOW TO USE:
1. Copy the checkpoint they need
2. Have them paste it in their notebook
3. They continue from there
""")
