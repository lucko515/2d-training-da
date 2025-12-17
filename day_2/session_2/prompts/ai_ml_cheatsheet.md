# AI-Assisted ML Quick Reference 🚀

> **Print this out!** Quick prompts and code snippets for every ML step.

---

## 🎯 The AI-Assisted Workflow

```
┌─────────────────────────────────────────────────────────────────┐
│  1. PROBLEM FRAMING    →  ChatGPT: "Frame my ML problem"        │
│  2. EDA                →  ChatGPT: "What should I analyze?"     │
│  3. FEATURE ENG        →  ChatGPT: "Suggest features"           │
│  4. MODEL SELECTION    →  ChatGPT: "Which model?"               │
│  5. BUILD PIPELINE     →  Copilot: Write comments → code        │
│  6. EVALUATE           →  ChatGPT: "Interpret my results"       │
│  7. ERROR ANALYSIS     →  ChatGPT: "Why is my model failing?"   │
│  8. TUNE               →  ChatGPT: "What params to tune?"       │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📋 Quick Prompts by Step

### 1. Problem Framing
```
I have [DATA DESCRIPTION]. The business wants to [GOAL].
Help me frame this as an ML problem:
- What type of ML task?
- What should be my target?
- What challenges should I expect?
```

### 2. EDA
```
I'm doing EDA on [DATASET TYPE] for [TASK].
Give me a prioritized checklist of what to analyze.
```

### 3. Feature Engineering
```
For [TASK TYPE] on [DATA TYPE], suggest features 
beyond the basics. My data has [SPECIAL CHARACTERISTICS].
```

### 4. Model Selection
```
For [TASK] with [DATA SIZE], [CLASS DISTRIBUTION]:
What models should I try? Compare trade-offs.
Constraints: [SPEED/INTERPRETABILITY/ETC]
```

### 5. Evaluation
```
My classification report shows:
[PASTE REPORT]
Explain what each metric means for my business.
Which class is struggling and why?
```

### 6. Error Analysis
```
My model made these mistakes:
[PASTE 3-5 EXAMPLES]
What patterns do you see? How can I improve?
```

### 7. Hyperparameter Tuning
```
I'm using [MODEL] for [TASK].
What hyperparameters should I tune and in what ranges?
Prioritize by impact.
```

---

## 💻 Code Snippets

### Load & Explore
```python
df = pd.read_csv('data.csv')
print(f"Shape: {df.shape}")
print(f"Classes: {df['target'].value_counts()}")
```

### Train-Test Split (STRATIFIED!)
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y  # CRITICAL for imbalance!
)
```

### Basic Pipeline
```python
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words='english'
    )),
    ('clf', LogisticRegression(
        class_weight='balanced',  # Handle imbalance!
        max_iter=1000
    ))
])

pipeline.fit(X_train, y_train)
```

### Evaluate
```python
from sklearn.metrics import classification_report, confusion_matrix

y_pred = pipeline.predict(X_test)
print(classification_report(y_test, y_pred))
```

### Find Errors
```python
errors = X_test[y_pred != y_test]
print("Misclassified samples:")
print(errors.head(10))
```

---

## ⚠️ Common Mistakes to Avoid

| ❌ Don't | ✅ Do |
|----------|-------|
| Forget stratify on imbalanced data | `stratify=y` in train_test_split |
| Use only accuracy | Look at per-class precision/recall |
| Skip EDA | Always check class distribution |
| Ignore errors | Analyze WHY model fails |
| Use default params | Tune at least max_features and C |

---

## 🔧 Classifier Quick Reference

| Model | Use When | Key Params |
|-------|----------|------------|
| **LogisticRegression** | Baseline, interpretability needed | `class_weight='balanced'`, `C` |
| **MultinomialNB** | Very fast, simple baseline | `alpha` (smoothing) |
| **LinearSVC** | Best text performance often | `class_weight='balanced'`, `C` |
| **RandomForest** | Non-linear patterns | `n_estimators`, `class_weight` |

---

## 📊 Metrics Quick Reference

| Metric | What It Means | When to Use |
|--------|---------------|-------------|
| **Accuracy** | Overall correctness | Balanced classes only! |
| **Precision** | Of predicted positive, how many correct? | Cost of false positives high |
| **Recall** | Of actual positive, how many found? | Can't miss any (complaints!) |
| **F1** | Balance of precision & recall | General purpose |
| **Weighted F1** | F1 weighted by class size | Imbalanced data |

---

## 🤖 Copilot Tips

1. **Write descriptive comments first**
   ```python
   # Create TF-IDF vectorizer with max 5000 features and bigrams
   ```
   
2. **Be specific about parameters**
   ```python
   # Split data 80/20 with stratification, random_state=42
   ```

3. **Include context**
   ```python
   # For imbalanced sentiment classification, use balanced class weights
   ```

---

## 📝 Template: Exercise Approach

1. **Load data** → Check shape, columns
2. **Check imbalance** → `df['target'].value_counts()`
3. **Create X, y** → Text and labels
4. **Split stratified** → `stratify=y`
5. **Build pipeline** → TF-IDF + Classifier
6. **Train** → `pipeline.fit(X_train, y_train)`
7. **Predict** → `y_pred = pipeline.predict(X_test)`
8. **Evaluate** → `classification_report()`
9. **Analyze errors** → Find and explain failures

---

*Keep this handy during the capstone!* 🎓

