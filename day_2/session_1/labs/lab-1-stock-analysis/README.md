# Lab 1: Stock Analysis Crew

## Build a Multi-Agent System for Stock Analysis

### What You'll Build

A crew of 3 agents that:
1. **Researcher** — Gathers stock data and news
2. **Analyst** — Performs fundamental analysis
3. **Advisor** — Provides investment recommendation

### Files

```
lab-1-stock-analysis/
├── stock_crew.py      # Main crew definition
├── tools.py           # Custom tools for stock data
└── README.md          # This file
```

### Setup

```bash
pip install crewai crewai-tools yfinance langchain-openai
export OPENAI_API_KEY="your-key-here"
```

### Run

```python
python stock_crew.py
```

### Expected Output

```
=== STOCK ANALYSIS: AAPL ===

[Researcher] Gathering data on Apple Inc...
[Analyst] Analyzing fundamentals...
[Advisor] Formulating recommendation...

FINAL RECOMMENDATION:
Rating: BUY
Target Price: $195
Summary: ...
```

