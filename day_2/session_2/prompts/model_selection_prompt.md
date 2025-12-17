# Model Selection Prompts for ChatGPT

## Primary Prompt (Use in Demo)

```
I'm building a sentiment classifier for airline tweets.

Dataset characteristics:
- 14,000 tweets labeled as positive, negative, or neutral
- Class imbalance: 63% negative, 21% neutral, 16% positive  
- Features: TF-IDF vectors from tweet text
- Goal: Classify sentiment to route to appropriate customer service

What models should I consider? Think through the trade-offs for each:
1. Speed of training
2. Interpretability
3. Handling class imbalance
4. Expected performance

Recommend your top 2-3 choices with reasoning.
```

---

## Expected Response Topics

ChatGPT should discuss:

### Models to Consider
1. **Logistic Regression**
   - Fast, interpretable
   - Good baseline for text
   - Handles high-dimensional TF-IDF well

2. **Random Forest**
   - Handles imbalance with class_weight
   - Feature importance available
   - May need more data

3. **Naive Bayes (Multinomial)**
   - Classic text classifier
   - Very fast
   - Simple probabilistic model

4. **Support Vector Machine (SVM)**
   - Strong for text classification
   - LinearSVC is fast for TF-IDF
   - Less interpretable

5. **Gradient Boosting (XGBoost/LightGBM)**
   - Often best performance
   - Handles imbalance
   - Slower to train

### Key Trade-offs
- Interpretability vs Performance
- Training speed vs Accuracy
- Handling class imbalance

---

## Follow-Up Prompts

### For Handling Class Imbalance

```
My dataset has class imbalance (63% negative, 21% neutral, 16% positive).
What techniques can I use to handle this? Consider:
1. Resampling approaches
2. Algorithm-level approaches (class weights)
3. Evaluation metric choices
```

### For Evaluation Metrics

```
For a 3-class sentiment classifier with imbalanced classes,
what evaluation metrics should I use beyond accuracy?

The business cares most about:
- Not missing negative tweets (customer complaints)
- Understanding where the model makes mistakes
```

### For Hyperparameter Tuning

```
I'm using Logistic Regression for text classification.
What hyperparameters should I tune, and what ranges?

Current setup:
- TF-IDF with default settings
- Logistic Regression with default C=1.0
```

---

## Key Teaching Points

When showing the response:

1. **"AI researches, YOU decide"**
   - ChatGPT lists options
   - You pick based on your constraints

2. **"Context matters"**
   - The prompt includes dataset size, imbalance, features
   - Better prompts = better recommendations

3. **"Validate the advice"**
   - AI can be wrong
   - Test multiple approaches

4. **"Start simple"**
   - Logistic Regression is often a great baseline
   - Complex models aren't always better

