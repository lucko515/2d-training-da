# Lab 2: Data Analysis Pipeline Crew

## Build an Automated Data Analysis System

### What You'll Build

A crew of 4 agents that form a complete data analysis pipeline:
1. **Data Collector** — Loads and inspects CSV data
2. **Data Cleaner** — Identifies and fixes data quality issues
3. **Data Analyst** — Performs statistical analysis
4. **Report Writer** — Creates executive summary

### Files

```
lab-2-data-analysis/
├── data_crew.py       # Main crew definition
├── tools.py           # Custom tools for data operations
├── sample_data.csv    # Sample dataset for testing
└── README.md          # This file
```

### Setup

```bash
pip install crewai crewai-tools pandas numpy langchain-openai
export OPENAI_API_KEY="your-key-here"
```

### Run

```python
python data_crew.py --file sample_data.csv --question "What factors affect customer satisfaction?"
```

### Expected Output

```
=== DATA ANALYSIS PIPELINE ===

[Collector] Loading and inspecting data...
[Cleaner] Identifying data quality issues...
[Analyst] Performing statistical analysis...
[Reporter] Creating executive summary...

FINAL REPORT:
================
Executive Summary...
Key Findings...
Recommendations...
```

### The Pipeline

```
CSV File → [Collector] → [Cleaner] → [Analyst] → [Reporter] → Report
              │             │            │            │
              ▼             ▼            ▼            ▼
          Raw Data    Clean Data    Insights    Summary
```

