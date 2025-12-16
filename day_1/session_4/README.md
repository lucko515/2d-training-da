# Session 4: End-to-End Data Pipeline with AI

## 🎯 Capstone Project - Day 1

Build a complete data processing pipeline using AI tools: ChatGPT prompting, GitHub Copilot, and OpenAI API.

---

## 📁 File Structure

```
session-4-day-1/
│
├── 📂 data/
│   └── airline_satisfaction_messy.csv     # The messy dataset (300 rows)
│
├── 📂 notebooks/                          # ALL notebooks in order
│   │
│   │ ══════ INTRO (Facilitator presents) ══════
│   ├── 00_session_intro.ipynb             # Demo the problem & data
│   │
│   │ ══════ TRACK A: Manual AI ══════
│   ├── 01_eda_exercise.ipynb              # EDA with ChatGPT prompts
│   ├── 02_cleaning_exercise.ipynb         # Cleaning with Copilot
│   ├── 03_features_exercise.ipynb         # Feature engineering
│   │
│   │ ══════ TRACK B: Programmatic AI ══════
│   ├── 01b_eda_api.ipynb                  # EDA via OpenAI API
│   ├── 02b_cleaning_api.ipynb             # AI generates cleaning code
│   ├── 03b_model_selection_api.ipynb      # AI recommends algorithms
│   │
│   │ ══════ SOLUTION (Facilitator only) ══════
│   └── 99_complete_solution.ipynb         # Full working pipeline
│
├── FACILITATOR_GUIDE.md                   # Session script
├── README.md                              # This file
└── requirements.txt                       # Python dependencies
```

---

## ⏰ Session Flow (90 minutes)

| Order | Notebook | Duration | Who Does What |
|-------|----------|----------|---------------|
| 1 | `00_session_intro.ipynb` | 10 min | **Facilitator presents** |
| 2 | `01_eda_exercise.ipynb` | 20 min | **Participants work** |
| 3 | `02_cleaning_exercise.ipynb` | 25 min | **Participants work** |
| 4 | `03_features_exercise.ipynb` | 25 min | **Participants work** |
| 5 | Validation & Wrap-up | 10 min | **Everyone celebrates** |

---

## 🛤️ Two Learning Tracks

### Track A: Manual AI (Recommended)
- Copy-paste data to ChatGPT/Claude
- Write comments, let Copilot generate code
- Great for learning the workflow
- **Files:** `01_eda_exercise`, `02_cleaning_exercise`, `03_features_exercise`

### Track B: Programmatic AI (Advanced)
- Call OpenAI API directly from Python
- AI generates, executes, and validates code
- Production-ready approach
- Requires OpenAI API key
- **Files:** `01b_eda_api`, `02b_cleaning_api`, `03b_model_selection_api`

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Set OpenAI API Key for Track B
```bash
export OPENAI_API_KEY="your-api-key-here"
```

### 3. Open the Intro Notebook
```bash
cd notebooks
jupyter notebook 00_session_intro.ipynb
```

---

## 🔴 Data Quality Issues to Find

The messy dataset contains intentional problems:

| Column | Issue |
|--------|-------|
| `age` | 'NA' strings, negative values, ages > 120 |
| `gender` | M/F/Male/Female/male/MALE/f |
| `customer_type` | Case variations, missing values |
| `flight_class` | Case variations |
| `flight_date` | 5+ different date formats |
| `departure_delay` | -999 as missing placeholder |
| `arrival_delay` | -999 as missing placeholder |
| `ticket_price` | Comma formatting ("1,250.00") |
| `satisfaction` | Some missing values (target variable!) |
| `loyalty_tier` | Some missing values |

---

## 📊 Features to Engineer

| Feature | Description |
|---------|-------------|
| `delay_category` | 'none', 'short', 'medium', 'long' |
| `time_of_day` | 'morning', 'afternoon', 'evening', 'night' |
| `is_weekend` | True/False from flight_date |
| `service_score` | Average of 10 service rating columns |
| `customer_value` | loyalty_tier + flight_class as number |
| `route_popularity` | Frequency encoding of routes |

---

## 📝 For Facilitators

See `FACILITATOR_GUIDE.md` for:
- Complete session script
- Word-for-word what to say
- Timing cues
- Troubleshooting tips
