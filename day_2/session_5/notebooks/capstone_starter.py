"""
================================================================================
🎯 CAPSTONE: Full Sentiment Analysis Application
================================================================================

THE GRAND FINALE! 🎉

Build a complete, end-to-end sentiment analysis application combining 
ALL skills from both days!

⏱️ MILESTONES:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
│ Milestone 1 │ 3:50-4:05 │ 15 min │ Data Loading & EDA               │
│ Milestone 2 │ 4:05-4:25 │ 20 min │ Preprocessing & ML Model         │
│ Milestone 3 │ 4:25-4:40 │ 15 min │ Visualizations & Executive Report│
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

✅ SUCCESS CRITERIA:
┌────────────────────────────────────────────────────────────────────────────┐
│  ☐ Working ML model with classification report                            │
│  ☐ At least 2 visualizations saved as PNG                                 │
│  ☐ Executive summary generated                                            │
│  ⭐ BONUS: Use an agent for any step                                       │
└────────────────────────────────────────────────────────────────────────────┘

💡 USE ANY APPROACH:
- ChatGPT/Claude for research and decisions
- Copilot for coding
- Agents for automation
- Whatever works for YOU!

🏆 REMEMBER: Completion > Perfection
   Any working solution is a WIN!

================================================================================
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
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    ConfusionMatrixDisplay
)

import warnings
warnings.filterwarnings('ignore')

# Set visualization style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300

print("=" * 80)
print("🚀 CAPSTONE: AIRLINE SENTIMENT ANALYSIS APPLICATION")
print("=" * 80)
print("\n🎯 Goal: Build a complete sentiment analysis application")
print("⏱️ Time: 50 minutes across 3 milestones")
print("📚 Skills: EDA + ML + Visualization + AI Assistance")


# ==============================================================================
# ==============================================================================
#
#                    MILESTONE 1: DATA LOADING & EDA
#                         (15 minutes | 3:50-4:05)
#
# ==============================================================================
# ==============================================================================

print("\n")
print("█" * 80)
print("█" + " " * 78 + "█")
print("█" + "    MILESTONE 1: DATA LOADING & EDA".center(78) + "█")
print("█" + "    Time: 15 minutes | Checkpoint: 4:05".center(78) + "█")
print("█" + " " * 78 + "█")
print("█" * 80)

"""
🎯 GOAL: Understand your data before modeling

📋 TASKS:
1. Load the Twitter airline sentiment dataset
2. Explore the data structure
3. Analyze sentiment distribution
4. Identify data quality issues
5. Look at sample tweets

💡 SUGGESTED APPROACH:
- Use ChatGPT to explore: Upload data and ask questions
- Quick prompts:
  • "What's the sentiment distribution?"
  • "Which airlines have the worst sentiment?"
  • "What are common complaints?"
"""

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1.1: LOAD THE DATA
# ─────────────────────────────────────────────────────────────────────────────

print("\n")
print("─" * 70)
print("📥 STEP 1.1: LOAD THE DATA")
print("─" * 70)

# Load the Twitter airline sentiment dataset
df = pd.read_csv('../data/twitter_airline_sentiment.csv')

print(f"✅ Loaded dataset!")
print(f"   Shape: {df.shape}")
print(f"   Columns: {list(df.columns)}")

# TODO: Examine the first few rows
# Hint: df.head()

# YOUR CODE HERE:




# ─────────────────────────────────────────────────────────────────────────────
# STEP 1.2: EXPLORE DATA STRUCTURE
# ─────────────────────────────────────────────────────────────────────────────

print("\n")
print("─" * 70)
print("🔍 STEP 1.2: EXPLORE DATA STRUCTURE")
print("─" * 70)

# TODO: Explore the data structure
# - What columns exist?
# - What are the data types?
# - Are there missing values?
# - What are the unique values in key columns?

# Hint prompts for ChatGPT:
# "Describe this dataframe's structure"
# "Are there any missing values?"

# YOUR CODE HERE:

# Check data types


# Check for missing values


# Check unique values in sentiment column


# Check unique values in airline column




# ─────────────────────────────────────────────────────────────────────────────
# STEP 1.3: ANALYZE SENTIMENT DISTRIBUTION
# ─────────────────────────────────────────────────────────────────────────────

print("\n")
print("─" * 70)
print("📊 STEP 1.3: ANALYZE SENTIMENT DISTRIBUTION")
print("─" * 70)

# TODO: Analyze the distribution of sentiments
# - How many tweets in each sentiment category?
# - What percentage is each?
# - Is there class imbalance?

# YOUR CODE HERE:

# Sentiment value counts


# Sentiment percentages




print("\n⚠️ NOTE: Is there class imbalance? (This affects modeling!)")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1.4: ANALYZE BY AIRLINE
# ─────────────────────────────────────────────────────────────────────────────

print("\n")
print("─" * 70)
print("✈️ STEP 1.4: ANALYZE BY AIRLINE")
print("─" * 70)

# TODO: Analyze sentiment by airline
# - Which airline has the most tweets?
# - Which airline has the most negative sentiment?
# - Which airline has the best sentiment?

# YOUR CODE HERE:

# Tweets per airline


# Sentiment breakdown by airline




# ─────────────────────────────────────────────────────────────────────────────
# STEP 1.5: EXAMINE SAMPLE TWEETS
# ─────────────────────────────────────────────────────────────────────────────

print("\n")
print("─" * 70)
print("📝 STEP 1.5: EXAMINE SAMPLE TWEETS")
print("─" * 70)

# TODO: Look at sample tweets from each sentiment category
# - What do positive tweets look like?
# - What do negative tweets mention?
# - What characterizes neutral tweets?

# YOUR CODE HERE:

# Sample positive tweets


# Sample negative tweets


# Sample neutral tweets




# ─────────────────────────────────────────────────────────────────────────────
# MILESTONE 1 CHECKPOINT
# ─────────────────────────────────────────────────────────────────────────────

print("\n")
print("=" * 70)
print("✅ MILESTONE 1 CHECKPOINT")
print("=" * 70)

print("""
Before moving to Milestone 2, verify:

☐ Data loaded successfully
☐ Understand the sentiment distribution (likely imbalanced!)
☐ Know which airline has worst/best sentiment
☐ Examined sample tweets from each category

📊 KEY INSIGHTS TO CARRY FORWARD:
- Total samples: ___
- Class imbalance: ___% negative, ___% neutral, ___% positive
- Worst airline: ___
- Main text column: 'text'
- Target column: 'airline_sentiment'

⏰ TIME CHECK: You should be at 4:05 now!
""")


# ==============================================================================
# ==============================================================================
#
#                    MILESTONE 2: PREPROCESSING & ML MODEL
#                         (20 minutes | 4:05-4:25)
#
# ==============================================================================
# ==============================================================================

print("\n")
print("█" * 80)
print("█" + " " * 78 + "█")
print("█" + "    MILESTONE 2: PREPROCESSING & ML MODEL".center(78) + "█")
print("█" + "    Time: 20 minutes | Checkpoint: 4:25".center(78) + "█")
print("█" + " " * 78 + "█")
print("█" * 80)

"""
🎯 GOAL: Build a working sentiment classifier

📋 TASKS:
1. Prepare features (X) and target (y)
2. Split data (stratified!)
3. Build a Pipeline (TF-IDF + Classifier)
4. Train the model
5. Evaluate with classification report

💡 SUGGESTED APPROACH:
- Use Copilot: Write comments, let it generate code
- Key comments to try:
  • "# Create train-test split with stratification"
  • "# Build text classification pipeline with TF-IDF"
  • "# Print classification report"
"""

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2.1: PREPARE FEATURES AND TARGET
# ─────────────────────────────────────────────────────────────────────────────

print("\n")
print("─" * 70)
print("📋 STEP 2.1: PREPARE FEATURES AND TARGET")
print("─" * 70)

# TODO: Create X (features) and y (target)
# X = text column
# y = sentiment column

# YOUR CODE HERE:

# Create X from the text column


# Create y from the sentiment column


# Print shapes to verify




# ─────────────────────────────────────────────────────────────────────────────
# STEP 2.2: TRAIN-TEST SPLIT
# ─────────────────────────────────────────────────────────────────────────────

print("\n")
print("─" * 70)
print("🔀 STEP 2.2: TRAIN-TEST SPLIT")
print("─" * 70)

# TODO: Split data into training and test sets
# CRITICAL: Use stratify=y to maintain class proportions!
#
# Parameters:
# - test_size=0.2
# - random_state=42
# - stratify=y

# YOUR CODE HERE:

# Hint: Write this comment and let Copilot complete:
# Split data into train and test sets with stratification




# Print sizes to verify
# print(f"Training set: {len(X_train)} samples")
# print(f"Test set: {len(X_test)} samples")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2.3: BUILD THE PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

print("\n")
print("─" * 70)
print("🔧 STEP 2.3: BUILD THE PIPELINE")
print("─" * 70)

"""
TODO: Create a sklearn Pipeline with:
1. TfidfVectorizer - converts text to numerical features
2. Classifier - predicts sentiment

RECOMMENDED SETTINGS:
┌──────────────────────────────────────────────────────────────────────────┐
│ TfidfVectorizer(                                                         │
│     max_features=5000,      # Limit vocabulary                           │
│     ngram_range=(1, 2),     # Unigrams and bigrams                       │
│     stop_words='english'    # Remove common words                        │
│ )                                                                        │
├──────────────────────────────────────────────────────────────────────────┤
│ LogisticRegression(                                                      │
│     class_weight='balanced', # Handle class imbalance!                   │
│     max_iter=1000,           # Ensure convergence                        │
│     random_state=42                                                      │
│ )                                                                        │
└──────────────────────────────────────────────────────────────────────────┘
"""

# YOUR CODE HERE:

# Hint: Write this comment and let Copilot complete:
# Create text classification pipeline with TF-IDF and Logistic Regression




# Print pipeline structure
# print(f"Pipeline:\n{pipeline}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2.4: TRAIN THE MODEL
# ─────────────────────────────────────────────────────────────────────────────

print("\n")
print("─" * 70)
print("⚡ STEP 2.4: TRAIN THE MODEL")
print("─" * 70)

# TODO: Train (fit) the pipeline on training data

# YOUR CODE HERE:

# Hint: Write this comment and let Copilot complete:
# Train the pipeline on training data




# print("✅ Model trained!")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2.5: EVALUATE THE MODEL
# ─────────────────────────────────────────────────────────────────────────────

print("\n")
print("─" * 70)
print("📊 STEP 2.5: EVALUATE THE MODEL")
print("─" * 70)

# TODO: Make predictions and evaluate

# YOUR CODE HERE:

# Make predictions on test data


# Calculate accuracy


# Print classification report




# ─────────────────────────────────────────────────────────────────────────────
# STEP 2.6: TEST WITH CUSTOM TWEETS (Optional)
# ─────────────────────────────────────────────────────────────────────────────

print("\n")
print("─" * 70)
print("🧪 STEP 2.6: TEST WITH CUSTOM TWEETS (Optional)")
print("─" * 70)

# TODO: Test your model with custom tweets

test_tweets = [
    "This airline is amazing! Best flight ever!",
    "Terrible service. Lost my luggage and no one helped.",
    "What time does check-in open?",
    "The crew was so rude. Never flying with them again!",
    "Thank you for the wonderful experience!"
]

# YOUR CODE HERE:

# Make predictions on test tweets


# Print results




# ─────────────────────────────────────────────────────────────────────────────
# MILESTONE 2 CHECKPOINT
# ─────────────────────────────────────────────────────────────────────────────

print("\n")
print("=" * 70)
print("✅ MILESTONE 2 CHECKPOINT")
print("=" * 70)

print("""
Before moving to Milestone 3, verify:

☐ Created X and y correctly
☐ Split data with stratify=y
☐ Built Pipeline with TF-IDF + Classifier
☐ Model trained without errors
☐ Classification report printed

📊 KEY METRICS TO INCLUDE IN SUMMARY:
- Accuracy: ___%
- Best performing class: ___
- Worst performing class: ___

⏰ TIME CHECK: You should be at 4:25 now!
""")


# ==============================================================================
# ==============================================================================
#
#                    MILESTONE 3: VISUALIZATIONS & REPORT
#                         (15 minutes | 4:25-4:40)
#
# ==============================================================================
# ==============================================================================

print("\n")
print("█" * 80)
print("█" + " " * 78 + "█")
print("█" + "    MILESTONE 3: VISUALIZATIONS & REPORT".center(78) + "█")
print("█" + "    Time: 15 minutes | Checkpoint: 4:40".center(78) + "█")
print("█" + " " * 78 + "█")
print("█" * 80)

"""
🎯 GOAL: Create visualizations and executive summary

📋 TASKS:
1. Create sentiment distribution visualization
2. Create sentiment by airline visualization
3. Generate executive summary with AI

💡 SUGGESTED APPROACH:
- Use LEGO prompting for visualizations
- Include specific requirements (colors, labels, size)
- Use ChatGPT to generate executive summary from metrics
"""

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3.1: VISUALIZATION 1 - SENTIMENT DISTRIBUTION
# ─────────────────────────────────────────────────────────────────────────────

print("\n")
print("─" * 70)
print("📊 STEP 3.1: VISUALIZATION 1 - SENTIMENT DISTRIBUTION")
print("─" * 70)

"""
TODO: Create a bar chart showing sentiment distribution

LEGO PROMPT TEMPLATE:
"Create a bar chart showing sentiment distribution.
- Colors: red for negative, yellow for neutral, green for positive
- Add value labels with count and percentage
- Title: 'Sentiment Distribution'
- Figure size: 10x6
- Remove top/right spines
- Save as PNG at 300 DPI"
"""

# YOUR CODE HERE:




# Save visualization
# plt.savefig('viz1_sentiment_distribution.png', dpi=300, bbox_inches='tight')


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3.2: VISUALIZATION 2 - SENTIMENT BY AIRLINE
# ─────────────────────────────────────────────────────────────────────────────

print("\n")
print("─" * 70)
print("📊 STEP 3.2: VISUALIZATION 2 - SENTIMENT BY AIRLINE")
print("─" * 70)

"""
TODO: Create a grouped bar chart comparing sentiment across airlines

LEGO PROMPT TEMPLATE:
"Create a grouped bar chart showing sentiment by airline.
- Group bars by airline
- Three bars per airline: negative, neutral, positive
- Show percentages
- Sort by negative sentiment (worst first)
- Legend in upper right
- Figure size: 12x7"
"""

# YOUR CODE HERE:




# Save visualization
# plt.savefig('viz2_sentiment_by_airline.png', dpi=300, bbox_inches='tight')


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3.3: ADDITIONAL VISUALIZATION (Choose One)
# ─────────────────────────────────────────────────────────────────────────────

print("\n")
print("─" * 70)
print("📊 STEP 3.3: ADDITIONAL VISUALIZATION (Choose One)")
print("─" * 70)

"""
Choose ONE of these:

OPTION A: Confusion Matrix
- Visualize model predictions vs actual
- Use ConfusionMatrixDisplay

OPTION B: Word Cloud
- From negative tweets
- Red color scheme

OPTION C: Complaint Categories
- Horizontal bar chart
- Top 5-7 categories
"""

# YOUR CODE HERE:




# Save visualization
# plt.savefig('viz3_additional.png', dpi=300, bbox_inches='tight')


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3.4: EXECUTIVE SUMMARY
# ─────────────────────────────────────────────────────────────────────────────

print("\n")
print("─" * 70)
print("📝 STEP 3.4: EXECUTIVE SUMMARY")
print("─" * 70)

"""
TODO: Generate an executive summary using AI

STEP 1: Calculate your metrics
STEP 2: Create a prompt with specific numbers
STEP 3: Use ChatGPT to generate the summary
"""

# YOUR METRICS (fill in from your analysis):

total_tweets = len(df)
# negative_pct = ___
# neutral_pct = ___
# positive_pct = ___
# model_accuracy = ___
# worst_airline = ___
# best_airline = ___

# Print metrics
print(f"""
📊 METRICS FOR EXECUTIVE SUMMARY:
{'─' * 40}
Total tweets analyzed: {total_tweets}
Sentiment: ___% negative, ___% neutral, ___% positive
Model accuracy: ___%
Worst airline: ___
Best airline: ___
""")

# PROMPT TEMPLATE FOR CHATGPT:
print("""
🤖 EXECUTIVE SUMMARY PROMPT:
{'─' * 60}
"Based on these airline sentiment analysis results:

- Total tweets: [X]
- Negative: [X]%, Neutral: [X]%, Positive: [X]%
- Model accuracy: [X]%
- Worst airline: [X] ([X]% negative)
- Best airline: [X] ([X]% positive)

Write a 3-paragraph executive summary for airline leadership.
Include: key findings, business impact, 3 recommendations."
""")

# PASTE YOUR EXECUTIVE SUMMARY HERE:

"""
YOUR EXECUTIVE SUMMARY:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

[Paste your AI-generated summary here]

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""


# ─────────────────────────────────────────────────────────────────────────────
# MILESTONE 3 CHECKPOINT
# ─────────────────────────────────────────────────────────────────────────────

print("\n")
print("=" * 70)
print("✅ MILESTONE 3 CHECKPOINT")
print("=" * 70)

print("""
Before the showcase, verify:

☐ Visualization 1 saved (sentiment distribution)
☐ Visualization 2 saved (sentiment by airline)
☐ At least one additional visualization
☐ Executive summary generated

📁 YOUR FILES:
- viz1_sentiment_distribution.png
- viz2_sentiment_by_airline.png
- viz3_additional.png

⏰ TIME CHECK: You should be at 4:40 now!
""")


# ==============================================================================
# ==============================================================================
#
#                         ⭐ BONUS: USE AN AGENT
#
# ==============================================================================
# ==============================================================================

print("\n")
print("█" * 80)
print("█" + " " * 78 + "█")
print("█" + "    ⭐ BONUS: USE AN AGENT".center(78) + "█")
print("█" + " " * 78 + "█")
print("█" * 80)

"""
⭐ BONUS CHALLENGE: Use CrewAI for any step!

Ideas:
- EDA agent that explores the data
- Visualization agent that creates charts
- Report writer agent that generates summaries
- Data analyst agent that finds insights

Example structure:
```python
from crewai import Agent, Task, Crew

analyst = Agent(
    role="Data Analyst",
    goal="Analyze sentiment patterns in airline tweets",
    backstory="Expert data analyst specializing in NLP and social media"
)

task = Task(
    description="Analyze the sentiment data and provide 3 key insights",
    expected_output="Bullet points with insights and supporting statistics",
    agent=analyst
)

crew = Crew(agents=[analyst], tasks=[task])
result = crew.kickoff()
```
"""

# YOUR AGENT CODE HERE (if attempting bonus):




# ==============================================================================
# ==============================================================================
#
#                         🏆 FINAL CHECKLIST
#
# ==============================================================================
# ==============================================================================

print("\n")
print("=" * 80)
print("🏆 FINAL CHECKLIST")
print("=" * 80)

print("""
┌────────────────────────────────────────────────────────────────────────────┐
│  REQUIRED:                                                                 │
│  ☐ Working ML model with classification report                            │
│  ☐ At least 2 visualizations saved as PNG                                 │
│  ☐ Executive summary generated                                            │
│                                                                            │
│  BONUS:                                                                    │
│  ☐ Used an agent for any step                                             │
│  ☐ Created 3+ visualizations                                              │
│  ☐ Tested model with custom tweets                                        │
└────────────────────────────────────────────────────────────────────────────┘

📁 FILES YOU SHOULD HAVE:
- viz1_sentiment_distribution.png
- viz2_sentiment_by_airline.png
- viz3_*.png (optional)

📊 METRICS TO SHARE:
- Model accuracy: ___%
- Key finding: ___

🎤 PREPARE FOR SHOWCASE:
- What approach did you use? (ChatGPT? Copilot? Agents?)
- What's your key finding?
- What would you do with more time?

🎉 CONGRATULATIONS!
You've built a complete sentiment analysis application!
""")

print("=" * 80)
print("🎯 CAPSTONE COMPLETE! PREPARE FOR SHOWCASE!")
print("=" * 80)
