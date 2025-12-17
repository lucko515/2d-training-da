# AI Prompts Library for ML Workflows

> **Facilitator Guide**: Use these prompts throughout Session 2 to demonstrate AI-assisted ML at every step. Each section includes the prompt, expected response highlights, and teaching points.

---

## Table of Contents
1. [Problem Framing](#1-problem-framing)
2. [Exploratory Data Analysis (EDA)](#2-exploratory-data-analysis)
3. [Feature Engineering](#3-feature-engineering)
4. [Model Selection](#4-model-selection)
5. [Evaluation Metrics](#5-evaluation-metrics)
6. [Error Analysis](#6-error-analysis)
7. [Hyperparameter Tuning](#7-hyperparameter-tuning)
8. [Production Considerations](#8-production-considerations)

---

## 1. Problem Framing

### Primary Prompt
```
I have a dataset of customer tweets about airlines. The business wants to 
automatically route complaints to the right customer service team.

Help me frame this as an ML problem:
1. What type of ML task is this?
2. What should be my target variable?
3. What are potential challenges I should anticipate?
4. What success metrics should I track?
5. What questions should I ask the business stakeholders?
```

### Expected Response Highlights
- **Task Type**: Multi-class text classification
- **Target**: Sentiment (positive, negative, neutral) or custom categories
- **Challenges**: Class imbalance, short text, informal language, sarcasm
- **Metrics**: Recall on negative class, weighted F1, confusion matrix
- **Stakeholder Questions**: What's the cost of missing a complaint? False positive tolerance?

### Teaching Point
> "Notice how AI helped us think through the problem BEFORE writing code. This is where AI shines - it's like having a senior ML engineer available 24/7 to brainstorm."

---

## 2. Exploratory Data Analysis

### EDA Checklist Prompt
```
I'm starting exploratory data analysis on a tweet sentiment dataset 
for classification. What should I analyze before building my model?

Give me a prioritized checklist with:
- What to check
- Why it matters
- What to look for
```

### Expected Response Highlights
1. **Dataset basics**: rows, columns, types, missing values
2. **Target distribution**: class balance, majority class baseline
3. **Text characteristics**: length, vocabulary, special characters
4. **Sample inspection**: examples from each class
5. **Data quality**: duplicates, labeling errors, noise

### Data Quality Prompt
```
I found these potential issues in my tweet dataset:
- 15% of tweets are duplicates
- Some tweets are just "@airline" with no other text
- A few tweets have mixed sentiment ("Great flight but lost luggage")

How should I handle each of these?
```

### Text Characteristics Prompt
```
For text classification of tweets, what text characteristics 
should I analyze that might affect my model choice?

Consider:
- Length distribution
- Special characters
- Language patterns
```

### Teaching Point
> "AI generates checklists that catch things we might forget. It's like a code review, but for your data analysis plan."

---

## 3. Feature Engineering

### Feature Ideas Prompt
```
For airline tweet sentiment classification, what text features 
should I engineer beyond basic TF-IDF?

The tweets contain:
- @mentions of airline accounts
- Hashtags
- Emojis
- Informal language, abbreviations
- URLs

Suggest features grouped by:
1. Metadata features (non-text)
2. Text-derived features
3. Advanced features (if time permits)
```

### Expected Response Highlights

**Metadata Features**:
- has_mention (tweets @ airlines often complaints)
- has_hashtag (trending issues)
- tweet_hour (complaints peak at certain times?)
- is_reply vs original tweet

**Text-Derived Features**:
- exclamation_count (emotional intensity)
- question_marks (queries vs complaints)
- uppercase_ratio (SHOUTING = anger)
- word_count (length correlates with sentiment?)

**Advanced Features**:
- sentiment lexicon scores (VADER, TextBlob)
- entity extraction (airline, airport, issue type)
- LLM embeddings (semantic meaning)

### Text Cleaning Prompt
```
Write Python code to clean tweets for sentiment analysis.
Handle these specific cases:
- @mentions (keep or replace?)
- URLs 
- Emojis (they carry sentiment!)
- Repeated characters ("goooood")
- Common abbreviations

Explain each cleaning decision.
```

### LLM Feature Extraction Prompt
```
I want to use an LLM to extract structured features from tweets.
For this tweet: "@AmericanAir my flight was cancelled and no one is helping!"

What structured data could I extract with an LLM API call?
Show me a sample prompt and expected JSON output.
```

### Expected Response Highlights
```json
{
  "airline": "American Airlines",
  "issue_type": "cancellation",
  "emotion": "frustrated",
  "urgency": "high",
  "has_complaint": true,
  "sentiment_score": -0.8
}
```

### Teaching Point
> "Feature engineering is where domain knowledge meets ML. AI suggests features based on patterns it's seen in similar problems. But YOU decide which features make sense for YOUR business."

---

## 4. Model Selection

### Primary Prompt (Use in Demo)
```
I'm building a sentiment classifier for airline tweets.

Dataset characteristics:
- ~14,000 tweets labeled as positive, negative, or neutral
- Class imbalance: 63% negative, 21% neutral, 16% positive
- Features: TF-IDF vectors from tweet text
- Need interpretability for business stakeholders

Constraints:
- Must run quickly (< 1 second inference for single tweet)
- Should handle class imbalance well
- Prefer models where I can explain predictions

What models should I consider? For each, explain:
1. Why it might work well
2. Potential drawbacks
3. Key hyperparameters to tune

Recommend your top 2-3 choices.
```

### Expected Response Summary

| Model | Pros | Cons | Best For |
|-------|------|------|----------|
| Logistic Regression | Fast, interpretable, class_weight param | Linear only | Baseline ✓ |
| Naive Bayes | Very fast, text classic | No class_weight | Quick test |
| Linear SVM | Excellent for text | Less interpretable | Best perf |
| Random Forest | Handles imbalance | Slow with TF-IDF | Complex patterns |

### Deep-Dive Prompt
```
Compare Logistic Regression vs Linear SVM for text classification.

In what situations would you choose one over the other?
Consider: speed, interpretability, handling imbalance, calibration.
```

### Teaching Point
> "AI researches, YOU decide. ChatGPT lists options with trade-offs, but the final choice depends on YOUR constraints and requirements."

---

## 5. Evaluation Metrics

### Which Metrics Prompt
```
My sentiment classifier has imbalanced classes:
- 63% negative
- 21% neutral  
- 16% positive

The business cares most about:
- Not missing customer complaints (negative tweets)
- Understanding where the model fails
- Being able to explain performance to non-technical stakeholders

Which evaluation metrics should I focus on and why?
How should I present results to the business?
```

### Expected Response Highlights

**Primary Metrics**:
- **Recall (negative class)**: "Did we catch all complaints?" - CRITICAL
- **Precision (negative class)**: "Are flagged complaints real?"
- **Weighted F1**: Single number that handles imbalance
- **Confusion Matrix**: Visual of where model fails

**For Business**:
- "X% of complaints are correctly identified"
- "When we flag something as a complaint, we're right Y% of the time"
- "We miss Z% of complaints" (with examples)

### Metric Interpretation Prompt
```
My classification report shows:

              precision    recall  f1-score   support
    negative       0.85      0.91      0.88      1800
     neutral       0.62      0.48      0.54       600
    positive       0.78      0.72      0.75       400

Help me interpret this for a non-technical business stakeholder.
What's good? What needs improvement?
```

### Teaching Point
> "AI helps translate technical metrics into business language. This is critical for getting stakeholder buy-in."

---

## 6. Error Analysis

### Pattern Finding Prompt
```
My sentiment classifier made these mistakes:

1. "Thanks for the update, still waiting though..." 
   Actual: negative, Predicted: neutral

2. "Really? That's your solution?"
   Actual: negative, Predicted: neutral

3. "@united great job 🙄"
   Actual: negative, Predicted: positive

4. "Flight was on time"
   Actual: neutral, Predicted: positive

5. "Not the worst experience I've had"
   Actual: neutral, Predicted: positive

What patterns do you see in these errors?
How can I improve my model to handle these cases?
```

### Expected Response Highlights

**Pattern 1: Sarcasm** (example 3)
- Positive words with negative intent
- Solution: Emoji features, sarcasm detection, LLM embeddings

**Pattern 2: Subtle Negativity** (examples 1, 2)
- No explicitly negative words, but negative sentiment
- Solution: Bigram features ("still waiting", "really?")

**Pattern 3: Faint Praise / Negation** (examples 4, 5)
- Neutral statements misread as positive
- Solution: Negation handling, more neutral examples

### Improvement Ideas Prompt
```
My text classifier struggles with:
1. Sarcasm
2. Very short tweets (< 5 words)
3. Mixed sentiment in one tweet

For each problem, suggest 2-3 concrete solutions 
I could implement. Rank by effort vs impact.
```

### Teaching Point
> "Error analysis is where humans + AI = powerful. AI spots patterns in failures that we might miss, then suggests concrete fixes."

---

## 7. Hyperparameter Tuning

### What to Tune Prompt
```
I'm using TF-IDF + Logistic Regression for tweet sentiment.

What hyperparameters should I tune and in what ranges?
Prioritize by impact - what will give the biggest improvement?

Current setup:
- TfidfVectorizer with defaults
- LogisticRegression with class_weight='balanced'
```

### Expected Response Highlights

**High Impact (Tune First)**:
| Parameter | Range | Why |
|-----------|-------|-----|
| tfidf__max_features | [1000, 3000, 5000, 10000] | Controls vocabulary size |
| tfidf__ngram_range | [(1,1), (1,2), (1,3)] | Captures phrases |
| clf__C | [0.01, 0.1, 1.0, 10.0] | Regularization strength |

**Medium Impact**:
| Parameter | Range | Why |
|-----------|-------|-----|
| tfidf__min_df | [1, 2, 5] | Filters rare words |
| tfidf__max_df | [0.9, 0.95, 1.0] | Filters common words |

**Keep Fixed**:
- class_weight='balanced' (already handling imbalance)
- max_iter=1000 (ensure convergence)

### Grid Search Strategy Prompt
```
I have limited compute time (10 minutes max) for hyperparameter tuning.

My search space has 48 combinations (4x3x4 parameters).
5-fold CV would take too long.

How should I approach this efficiently?
```

### Expected Response Highlights
- Use 3-fold CV instead of 5-fold
- Start with coarse grid, then refine
- Use RandomizedSearchCV for larger spaces
- Prioritize most impactful parameters first

### Teaching Point
> "AI helps prioritize what to tune. Not all hyperparameters are equal - focus on high-impact ones first."

---

## 8. Production Considerations

### Deployment Prompt
```
My sentiment classifier is ready to deploy. 
It will process ~10,000 tweets per day in real-time.

What should I consider for production deployment?
Think about:
- Performance requirements
- Monitoring and maintenance
- Edge cases and failures
- Model updates
```

### Model Drift Prompt
```
My sentiment classifier has been in production for 3 months.
I'm noticing accuracy dropping on recent data.

What could cause this? How should I investigate?
What monitoring should I have set up?
```

### Teaching Point
> "AI helps anticipate production issues before they happen. This is the 'last mile' of ML that often gets overlooked."

---

## Quick Reference: Prompt Templates

### The "Help Me Choose" Pattern
```
I need to [TASK] for [CONTEXT].

My constraints:
- [CONSTRAINT 1]
- [CONSTRAINT 2]
- [CONSTRAINT 3]

What are my options? Compare trade-offs.
```

### The "Review My Work" Pattern
```
I did [ACTION] with [METHOD].

Here are my results:
[PASTE RESULTS]

What do you notice? What should I improve?
```

### The "Teach Me" Pattern
```
Explain [CONCEPT] in the context of [MY SPECIFIC PROBLEM].

I'm a [SKILL LEVEL] and need to [GOAL].
```

### The "Debug My Model" Pattern
```
My model is [PROBLEM DESCRIPTION].

Here are examples of failures:
[PASTE EXAMPLES]

What patterns do you see? How can I fix this?
```

---

## Tips for Effective AI Prompting in ML

1. **Be specific about your data**: Include dataset size, features, class distribution
2. **State your constraints**: Speed, interpretability, compute budget
3. **Provide context**: What's the business problem? Who's the user?
4. **Show examples**: Paste sample data, error cases, results
5. **Ask for trade-offs**: "Compare options" not "give me the answer"
6. **Iterate**: Follow up with clarifying questions
7. **Validate**: AI can be wrong - always test recommendations

---

## Common Mistakes to Avoid

❌ "What's the best model?" → Too vague
✅ "For my imbalanced 3-class text classification with 14k samples, what model should I try first?"

❌ "My model is bad" → No specifics
✅ "My model has 80% accuracy but only 30% recall on the minority class"

❌ "Write me a complete ML pipeline" → Too broad
✅ "Write the sklearn Pipeline for TF-IDF + LogisticRegression with balanced class weights"

---

*Last updated for Session 2, Day 2*

