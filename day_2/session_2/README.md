# Session 2, Day 2: ML Modeling with AI Assistance

## 45-Minute Focused Session (11:30 - 12:15)

**Theme**: AI assists at EVERY step of the ML lifecycle — not just coding!

---

## 🎯 What's Different About This Session

This session covers the **full end-to-end ML cycle** with AI assistance at each step:

```
┌─────────────────────────────────────────────────────────────────┐
│  1. PROBLEM FRAMING    →  ChatGPT: "Frame my ML problem"        │
│  2. EDA                →  ChatGPT: "What should I analyze?"     │
│  3. FEATURE ENG        →  ChatGPT: "Suggest features" ⭐        │
│  4. MODEL SELECTION    →  ChatGPT: "Which model?"               │
│  5. BUILD PIPELINE     →  Copilot: Write comments → code        │
│  6. EVALUATE           →  ChatGPT: "Interpret my results"       │
│  7. ERROR ANALYSIS     →  ChatGPT: "Why failing?" ⭐             │
│  8. TUNE               →  ChatGPT: "What params to tune?"       │
└─────────────────────────────────────────────────────────────────┘
```

⭐ = New differentiating content that goes beyond typical AI-coding demos

---

## Schedule

| Time | Duration | Activity |
|------|----------|----------|
| 11:30-11:33 | 3 min | Intro, frame AI-at-every-step |
| 11:33-11:50 | 17 min | **DEMO**: End-to-end AI-assisted ML |
| 11:50-12:10 | 20 min | **EXERCISE**: Build pipeline with AI guidance |
| 12:10-12:15 | 5 min | Debrief, transition to lunch |

---

## Files

```
session-2-day-2/
├── data/
│   └── airline_tweets.csv              # Sample tweet data
├── notebooks/
│   │
│   │ # --- QUICK SESSION MATERIALS (45 min) ---
│   ├── demo_ml_pipeline.ipynb          # Demo for session (9 steps)
│   ├── lab_exercise.ipynb              # Short exercise
│   ├── lab_solution.ipynb              # Solution (facilitator only)
│   │
│   │ # --- COMPREHENSIVE TUTORIALS ---
│   ├── ml_pipeline_ai_enhanced.ipynb   # 📘 Full tutorial: AI-Enhanced (14 steps)
│   ├── ml_pipeline_ai_driven.ipynb     # 📗 Full tutorial: AI-Driven with API (10 steps)
│   │
│   │ # --- COMPREHENSIVE EXERCISES ---
│   ├── exercise_ai_enhanced.ipynb      # 📝 Exercise: AI-Enhanced (14 steps, with TODOs)
│   └── exercise_ai_driven.ipynb        # 📝 Exercise: AI-Driven (10 steps, with TODOs)
│
├── prompts/
│   ├── ai_ml_prompts_library.md        # Complete prompt library (8 sections)
│   ├── ai_ml_cheatsheet.md             # Quick reference (print for participants!)
│   └── model_selection_prompt.md       # Original model selection prompt
├── FACILITATOR_GUIDE.md                # Detailed facilitation notes
└── README.md
```

### Notebook Comparison

| Notebook | Purpose | Steps | AI Approach |
|----------|---------|-------|-------------|
| **Quick Session (45 min)** |||
| `demo_ml_pipeline.ipynb` | Demo | 9 | ChatGPT prompts shown |
| `lab_exercise.ipynb` | Short exercise | 6 | TODO-based with prompts |
| **Comprehensive Tutorials** |||
| `ml_pipeline_ai_enhanced.ipynb` | Full tutorial | 14 | Human uses AI tools |
| `ml_pipeline_ai_driven.ipynb` | Full tutorial | 10 | Programmatic API calls |
| **Comprehensive Exercises** |||
| `exercise_ai_enhanced.ipynb` | Hands-on exercise | 14 | TODOs + ChatGPT prompts |
| `exercise_ai_driven.ipynb` | Hands-on exercise | 10 | TODOs + API integration |

---

## Learning Objectives

By the end, participants can:

1. ✅ Use ChatGPT to assist at every ML step (not just coding)
2. ✅ Engineer features with AI suggestions
3. ✅ Build sklearn pipelines with Copilot
4. ✅ Evaluate models with proper metrics for imbalanced data
5. ✅ Analyze errors using AI pattern recognition
6. ✅ Apply these skills in the capstone

---

## Key Materials

### For Facilitator
- `FACILITATOR_GUIDE.md` - Detailed pacing and talking points
- `notebooks/demo_ml_pipeline.ipynb` - Full demo covering all 8 steps
- `notebooks/lab_solution.ipynb` - Complete solution

### For Participants  
- `notebooks/lab_exercise.ipynb` - Guided lab exercise with prompts
- `prompts/ai_ml_cheatsheet.md` - **Print this!** Quick reference

### Prompts Library
- `prompts/ai_ml_prompts_library.md` - Comprehensive prompts for:
  - Problem framing
  - EDA guidance
  - Feature engineering ideas
  - Model selection
  - Evaluation interpretation
  - Error analysis
  - Hyperparameter tuning
  - Production considerations

---

## Quick Start

```python
# Load the data
import pandas as pd
df = pd.read_csv('data/airline_tweets.csv')

# Check class distribution (spoiler: imbalanced!)
print(df['sentiment'].value_counts(normalize=True))

# negative    0.63
# neutral     0.21  
# positive    0.16
```

---

## Key Messages

> **"AI assists at EVERY step"** — Problem framing, EDA, features, selection, building, evaluation, error analysis

> **"AI researches, YOU decide"** — ChatGPT gives options with trade-offs; you pick based on your constraints

> **"Error analysis is underrated"** — Paste failures into ChatGPT to get pattern insights

> **"Feature engineering with AI is powerful"** — LLMs understand domain context and suggest relevant features

---

## Two AI Approaches: Enhanced vs Driven

### 🔵 AI-Enhanced (`ml_pipeline_ai_enhanced.ipynb`)
- **You** drive the ML process
- Use ChatGPT/Copilot to get suggestions
- Copy/paste prompts manually
- Human interprets and decides
- **Best for**: Learning, exploration, one-time analysis

### 🟢 AI-Driven (`ml_pipeline_ai_driven.ipynb`)
- **AI** is programmatically integrated
- API calls to OpenAI within the notebook
- AI makes direct recommendations
- Fully reproducible and automatable
- **Best for**: Production pipelines, automated workflows

```
AI-Enhanced:  Human → ChatGPT (copy/paste) → Human decides → Code
AI-Driven:    Code → API call → AI response → Code acts on response
```

---

## What Makes This Session Valuable

1. **End-to-End Coverage** - Not just "Copilot writes code" but AI-assisted at every decision point

2. **Feature Engineering Focus** - Shows how LLMs can suggest domain-relevant features (has_mention, exclamation_count, etc.)

3. **Error Analysis with AI** - Demonstrates pasting misclassified examples into ChatGPT to understand failure patterns

4. **Practical Prompts Library** - Reusable prompts participants can use in their own work

5. **Cheatsheet** - Quick reference for the exercise and capstone

---

## Preparation Checklist

- [ ] Test demo notebook runs completely
- [ ] Print cheatsheets for participants
- [ ] Open ChatGPT in browser tab
- [ ] Have VS Code with Copilot ready
- [ ] Review facilitator guide pacing

---

*Part of United Airlines AI-Assisted Development Training, Day 2*
