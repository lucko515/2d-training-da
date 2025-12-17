"""
================================================================================
COMPLETE SOLUTION: Capstone Sentiment Analysis Application
================================================================================

⚠️ FACILITATOR ONLY — Do not share during exercise!

This is the complete working solution for all milestones.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from collections import Counter

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    ConfusionMatrixDisplay
)

import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300

print("=" * 80)
print("SOLUTION: AIRLINE SENTIMENT ANALYSIS APPLICATION")
print("=" * 80)


# ==============================================================================
# MILESTONE 1: DATA LOADING & EDA
# ==============================================================================

print("\n")
print("█" * 80)
print("█" + " MILESTONE 1: DATA LOADING & EDA ".center(78) + "█")
print("█" * 80)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1.1: LOAD THE DATA
# ─────────────────────────────────────────────────────────────────────────────

print("\n📥 Loading data...")
df = pd.read_csv('../data/twitter_airline_sentiment.csv')

print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"\nColumns: {list(df.columns)}")

print("\n📋 First 5 rows:")
print(df.head())

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1.2: EXPLORE DATA STRUCTURE
# ─────────────────────────────────────────────────────────────────────────────

print("\n🔍 Data structure:")
print(df.info())

print("\n🔍 Missing values:")
print(df.isnull().sum())

print("\n🔍 Unique values in key columns:")
print(f"   Sentiments: {df['airline_sentiment'].unique()}")
print(f"   Airlines: {df['airline'].unique()}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1.3: ANALYZE SENTIMENT DISTRIBUTION
# ─────────────────────────────────────────────────────────────────────────────

print("\n📊 SENTIMENT DISTRIBUTION:")
print("─" * 40)

sentiment_counts = df['airline_sentiment'].value_counts()
sentiment_pct = df['airline_sentiment'].value_counts(normalize=True) * 100

for sentiment in ['negative', 'neutral', 'positive']:
    count = sentiment_counts.get(sentiment, 0)
    pct = sentiment_pct.get(sentiment, 0)
    bar = "█" * int(pct / 2)
    print(f"   {sentiment:10}: {count:4} ({pct:5.1f}%) {bar}")

print("\n⚠️ CLASS IMBALANCE DETECTED!")
print("   Negative tweets dominate - will use class_weight='balanced'")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1.4: ANALYZE BY AIRLINE
# ─────────────────────────────────────────────────────────────────────────────

print("\n✈️ SENTIMENT BY AIRLINE:")
print("─" * 40)

airline_sentiment = pd.crosstab(
    df['airline'],
    df['airline_sentiment'],
    normalize='index'
) * 100

print(airline_sentiment.round(1))

# Find worst and best
if 'negative' in airline_sentiment.columns:
    worst_airline = airline_sentiment['negative'].idxmax()
    worst_pct = airline_sentiment['negative'].max()
    print(f"\n   Worst airline: {worst_airline} ({worst_pct:.0f}% negative)")

if 'positive' in airline_sentiment.columns:
    best_airline = airline_sentiment['positive'].idxmax()
    best_pct = airline_sentiment['positive'].max()
    print(f"   Best airline: {best_airline} ({best_pct:.0f}% positive)")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1.5: EXAMINE SAMPLE TWEETS
# ─────────────────────────────────────────────────────────────────────────────

print("\n📝 SAMPLE TWEETS:")
print("─" * 40)

for sentiment in ['positive', 'negative', 'neutral']:
    print(f"\n{sentiment.upper()}:")
    samples = df[df['airline_sentiment'] == sentiment]['text'].head(2)
    for i, sample in enumerate(samples, 1):
        text = sample[:70] + "..." if len(sample) > 70 else sample
        print(f"   {i}. \"{text}\"")

print("\n✅ MILESTONE 1 COMPLETE!")


# ==============================================================================
# MILESTONE 2: PREPROCESSING & ML MODEL
# ==============================================================================

print("\n")
print("█" * 80)
print("█" + " MILESTONE 2: PREPROCESSING & ML MODEL ".center(78) + "█")
print("█" * 80)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2.1: PREPARE FEATURES AND TARGET
# ─────────────────────────────────────────────────────────────────────────────

print("\n📋 Preparing features and target...")

X = df['text']
y = df['airline_sentiment']

print(f"   X shape: {X.shape}")
print(f"   y shape: {y.shape}")
print(f"   X type: {type(X).__name__}")
print(f"   y type: {type(y).__name__}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2.2: TRAIN-TEST SPLIT
# ─────────────────────────────────────────────────────────────────────────────

print("\n🔀 Splitting data...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"   Training set: {len(X_train)} samples")
print(f"   Test set: {len(X_test)} samples")

# Verify stratification
print("\n   Stratification check:")
train_dist = y_train.value_counts(normalize=True) * 100
test_dist = y_test.value_counts(normalize=True) * 100
for sentiment in ['negative', 'neutral', 'positive']:
    print(f"   {sentiment}: Train={train_dist.get(sentiment, 0):.1f}%, Test={test_dist.get(sentiment, 0):.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2.3: BUILD THE PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

print("\n🔧 Building pipeline...")

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words='english',
        min_df=2
    )),
    ('classifier', LogisticRegression(
        class_weight='balanced',
        max_iter=1000,
        random_state=42
    ))
])

print("   Pipeline structure:")
print(f"   {pipeline}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2.4: TRAIN THE MODEL
# ─────────────────────────────────────────────────────────────────────────────

print("\n⚡ Training model...")
pipeline.fit(X_train, y_train)
print("✅ Model trained!")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2.5: EVALUATE THE MODEL
# ─────────────────────────────────────────────────────────────────────────────

print("\n📊 EVALUATION:")
print("─" * 50)

y_pred = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n🎯 Accuracy: {accuracy:.1%}")

print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred))

print("\n📊 Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred, labels=['negative', 'neutral', 'positive'])
cm_df = pd.DataFrame(
    cm,
    index=['Actual: negative', 'Actual: neutral', 'Actual: positive'],
    columns=['Pred: negative', 'Pred: neutral', 'Pred: positive']
)
print(cm_df)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2.6: TEST WITH CUSTOM TWEETS
# ─────────────────────────────────────────────────────────────────────────────

print("\n🧪 TESTING WITH CUSTOM TWEETS:")
print("─" * 50)

test_tweets = [
    "This airline is amazing! Best flight ever!",
    "Terrible service. Lost my luggage and no one helped.",
    "What time does check-in open?",
    "The crew was so rude. Never flying with them again!",
    "Thank you for the wonderful experience!"
]

predictions = pipeline.predict(test_tweets)

for tweet, pred in zip(test_tweets, predictions):
    emoji = "😊" if pred == "positive" else "😡" if pred == "negative" else "😐"
    short_tweet = tweet[:45] + "..." if len(tweet) > 45 else tweet
    print(f"   {emoji} {pred:10} | \"{short_tweet}\"")

print("\n✅ MILESTONE 2 COMPLETE!")


# ==============================================================================
# MILESTONE 3: VISUALIZATIONS & REPORT
# ==============================================================================

print("\n")
print("█" * 80)
print("█" + " MILESTONE 3: VISUALIZATIONS & REPORT ".center(78) + "█")
print("█" * 80)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3.1: VISUALIZATION 1 - SENTIMENT DISTRIBUTION
# ─────────────────────────────────────────────────────────────────────────────

print("\n📊 Creating Visualization 1: Sentiment Distribution...")

fig1, ax1 = plt.subplots(figsize=(10, 6))

colors = {'negative': '#E74C3C', 'neutral': '#F39C12', 'positive': '#27AE60'}
sentiment_order = ['negative', 'neutral', 'positive']
counts = [sentiment_counts.get(s, 0) for s in sentiment_order]

bars = ax1.bar(
    sentiment_order,
    counts,
    color=[colors[s] for s in sentiment_order],
    edgecolor='white',
    linewidth=2
)

# Add labels
total = sum(counts)
for bar, count in zip(bars, counts):
    pct = count / total * 100
    ax1.text(
        bar.get_x() + bar.get_width()/2.,
        bar.get_height() + 0.3,
        f'{count}\n({pct:.1f}%)',
        ha='center',
        va='bottom',
        fontweight='bold',
        fontsize=11
    )

ax1.set_title('Distribution of Customer Sentiment', fontsize=14, fontweight='bold', pad=20)
ax1.set_xlabel('Sentiment Category', fontsize=12)
ax1.set_ylabel('Number of Tweets', fontsize=12)
ax1.set_xticklabels([s.capitalize() for s in sentiment_order], fontsize=11)
ax1.yaxis.grid(True, linestyle='--', alpha=0.7)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.set_ylim(0, max(counts) * 1.25)

plt.tight_layout()
plt.savefig('viz1_sentiment_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

print("   ✅ Saved: viz1_sentiment_distribution.png")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3.2: VISUALIZATION 2 - SENTIMENT BY AIRLINE
# ─────────────────────────────────────────────────────────────────────────────

print("\n📊 Creating Visualization 2: Sentiment by Airline...")

fig2, ax2 = plt.subplots(figsize=(12, 7))

# Sort by negative
airline_sentiment_sorted = airline_sentiment.sort_values('negative', ascending=False)

x = np.arange(len(airline_sentiment_sorted.index))
width = 0.25

for i, sentiment in enumerate(['negative', 'neutral', 'positive']):
    if sentiment in airline_sentiment_sorted.columns:
        values = airline_sentiment_sorted[sentiment].values
        bars = ax2.bar(
            x + i*width,
            values,
            width,
            label=sentiment.capitalize(),
            color=colors[sentiment],
            edgecolor='white'
        )
        
        for bar, val in zip(bars, values):
            if val > 5:
                ax2.text(
                    bar.get_x() + bar.get_width()/2.,
                    bar.get_height() + 1,
                    f'{val:.0f}%',
                    ha='center',
                    va='bottom',
                    fontsize=8,
                    fontweight='bold'
                )

ax2.set_xlabel('Airline', fontsize=12, fontweight='bold')
ax2.set_ylabel('Percentage of Tweets', fontsize=12, fontweight='bold')
ax2.set_title('Customer Sentiment by Airline (Sorted by Negative %)', fontsize=14, fontweight='bold', pad=20)
ax2.set_xticks(x + width)
ax2.set_xticklabels(airline_sentiment_sorted.index, fontsize=10)
ax2.legend(loc='upper right', fontsize=10)
ax2.set_ylim(0, 100)
ax2.yaxis.grid(True, linestyle='--', alpha=0.7)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('viz2_sentiment_by_airline.png', dpi=300, bbox_inches='tight')
plt.close()

print("   ✅ Saved: viz2_sentiment_by_airline.png")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3.3: VISUALIZATION 3 - CONFUSION MATRIX
# ─────────────────────────────────────────────────────────────────────────────

print("\n📊 Creating Visualization 3: Confusion Matrix...")

fig3, ax3 = plt.subplots(figsize=(8, 6))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred,
    labels=['negative', 'neutral', 'positive'],
    cmap='Blues',
    ax=ax3
)

ax3.set_title('Model Confusion Matrix', fontsize=14, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('viz3_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()

print("   ✅ Saved: viz3_confusion_matrix.png")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3.4: VISUALIZATION 4 - DASHBOARD (BONUS)
# ─────────────────────────────────────────────────────────────────────────────

print("\n📊 Creating Visualization 4: Dashboard (Bonus)...")

fig4, axes = plt.subplots(2, 2, figsize=(14, 10))
fig4.suptitle('Airline Sentiment Analysis Dashboard', fontsize=16, fontweight='bold')

# 1. Sentiment distribution pie
ax = axes[0, 0]
ax.pie(
    counts,
    labels=[s.capitalize() for s in sentiment_order],
    colors=[colors[s] for s in sentiment_order],
    autopct='%1.1f%%',
    startangle=90,
    explode=(0.02, 0.02, 0.02)
)
ax.set_title('Overall Sentiment', fontweight='bold')

# 2. Tweets per airline
ax = axes[0, 1]
tweets_per_airline = df['airline'].value_counts()
ax.barh(tweets_per_airline.index, tweets_per_airline.values, color='#3498DB', edgecolor='white')
ax.set_xlabel('Number of Tweets')
ax.set_title('Tweets per Airline', fontweight='bold')
ax.invert_yaxis()

# 3. Model performance
ax = axes[1, 0]
from sklearn.metrics import precision_recall_fscore_support
precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, labels=['negative', 'neutral', 'positive'])
x_pos = np.arange(3)
width = 0.25
ax.bar(x_pos - width, precision, width, label='Precision', color='#3498DB')
ax.bar(x_pos, recall, width, label='Recall', color='#E74C3C')
ax.bar(x_pos + width, f1, width, label='F1-Score', color='#27AE60')
ax.set_xticks(x_pos)
ax.set_xticklabels(['Negative', 'Neutral', 'Positive'])
ax.set_ylim(0, 1)
ax.legend(loc='upper right')
ax.set_title('Model Performance by Class', fontweight='bold')
ax.set_ylabel('Score')

# 4. Key metrics text
ax = axes[1, 1]
ax.axis('off')
metrics_text = f"""
KEY METRICS
{'─' * 30}

📊 Dataset Size: {len(df):,} tweets

📈 Sentiment Distribution:
   Negative: {sentiment_pct.get('negative', 0):.1f}%
   Neutral:  {sentiment_pct.get('neutral', 0):.1f}%
   Positive: {sentiment_pct.get('positive', 0):.1f}%

🎯 Model Accuracy: {accuracy:.1%}

✈️ Worst Airline: {worst_airline}
   ({worst_pct:.0f}% negative)

✈️ Best Airline: {best_airline}
   ({best_pct:.0f}% positive)
"""
ax.text(0.1, 0.9, metrics_text, transform=ax.transAxes, fontsize=12,
        verticalalignment='top', fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))

plt.tight_layout()
plt.savefig('viz4_dashboard.png', dpi=300, bbox_inches='tight')
plt.close()

print("   ✅ Saved: viz4_dashboard.png")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3.5: EXECUTIVE SUMMARY
# ─────────────────────────────────────────────────────────────────────────────

print("\n📝 EXECUTIVE SUMMARY:")
print("─" * 70)

executive_summary = f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXECUTIVE SUMMARY: Airline Sentiment Analysis
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

KEY FINDINGS:
Our analysis of {len(df):,} customer tweets reveals significant sentiment challenges 
across the airline industry. {sentiment_pct.get('negative', 0):.0f}% of all customer 
interactions express negative sentiment, compared to just {sentiment_pct.get('positive', 0):.0f}% 
positive feedback. Our machine learning model achieves {accuracy:.0%} accuracy in 
classifying sentiment, enabling real-time monitoring capabilities. {worst_airline} 
shows the highest negative sentiment at {worst_pct:.0f}%, while {best_airline} leads 
with {best_pct:.0f}% positive interactions.

BUSINESS IMPACT:
The predominance of negative sentiment ({sentiment_pct.get('negative', 0):.0f}%) 
represents significant brand risk, with each negative interaction reaching hundreds 
of potential customers via social media amplification. The stark contrast between 
worst-performing ({worst_airline}) and best-performing ({best_airline}) airlines 
suggests actionable improvement opportunities exist. Customer service and flight 
delays appear to be primary drivers of negative sentiment based on tweet content.

RECOMMENDATIONS:
1. Deploy real-time sentiment monitoring using our ML model with automated 
   escalation for negative mentions, targeting response within 30 minutes
2. Benchmark {worst_airline}'s operations against {best_airline} to identify 
   specific process improvements in customer service and delay communication
3. Implement proactive communication protocols for service disruptions, 
   converting potential negative experiences into loyalty opportunities

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

print(executive_summary)

print("\n✅ MILESTONE 3 COMPLETE!")


# ==============================================================================
# FINAL SUMMARY
# ==============================================================================

print("\n")
print("=" * 80)
print("🏆 CAPSTONE COMPLETE!")
print("=" * 80)

print(f"""
📊 DELIVERABLES:
{'─' * 50}

✅ ML Model:
   - Pipeline: TF-IDF + Logistic Regression
   - Accuracy: {accuracy:.1%}
   - Handles class imbalance

✅ Visualizations:
   - viz1_sentiment_distribution.png
   - viz2_sentiment_by_airline.png
   - viz3_confusion_matrix.png
   - viz4_dashboard.png (bonus)

✅ Executive Summary:
   - 3 paragraphs with specific metrics
   - Actionable recommendations

📁 FILES GENERATED:
   - viz1_sentiment_distribution.png
   - viz2_sentiment_by_airline.png
   - viz3_confusion_matrix.png
   - viz4_dashboard.png

🎤 SHOWCASE READY:
   - Approach: Copilot for code, LEGO for visualizations
   - Key finding: {worst_airline} has worst sentiment ({worst_pct:.0f}% negative)
   - With more time: Try different models, add word cloud, deeper analysis

🎉 Congratulations on completing the capstone!
""")

print("=" * 80)
print("END OF SOLUTION")
print("=" * 80)
