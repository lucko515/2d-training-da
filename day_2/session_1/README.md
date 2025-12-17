# Session 1, Day 2: Agentic AI Deep Dive with CrewAI

## 2-Hour Technical Workshop for Software Engineers

---

## 🎯 Learning Objectives

By the end of this workshop, participants will:

1. **Understand** the fundamental difference between LLM calls and autonomous agents
2. **Recognize** different agent architectures and when to use each
3. **Implement** custom tools that extend agent capabilities
4. **Design** multi-agent systems with clear role separation
5. **Build** production-ready agent crews with CrewAI

---

## 📋 Prerequisites

- Python 3.10+
- OpenAI API key
- Basic understanding of LLMs
- Familiarity with APIs

## 🔧 Setup

```bash
pip install crewai crewai-tools langchain-openai yfinance pandas
export OPENAI_API_KEY="sk-your-key-here"
```

---



## 🎓 Exercises Overview

### Exercise 01: LLM vs Agents
*Understanding the fundamental difference*

- Simple LLM API calls and their limitations
- Function calling as the bridge
- Building an agent loop from scratch
- The ReAct pattern: Observe → Think → Act

### Exercise 02: First CrewAI Agent
*From scratch code to framework magic*

- The CrewAI mental model (Crew → Agents → Tasks)
- Role, Goal, Backstory - why they matter
- Creating and running your first agent
- Using variables in tasks

### Exercise 03: Tools Deep Dive
*Giving agents real-world capabilities*

- Why tools transform chatbots into agents
- Anatomy of a tool: name, description, parameters
- Design principles: single responsibility, clear descriptions
- Connecting tools to agents

### Exercise 04: Multi-Agent Patterns
*Orchestrating teams of agents*

- When to use multiple agents (decision framework)
- Sequential pattern (pipeline)
- Debate pattern (adversarial)
- Context passing between agents

---

## 🧪 Labs Overview

### Lab 1: Stock Analysis Crew

Build a 3-agent system for comprehensive stock analysis:

| Agent | Role | Tools |
|-------|------|-------|
| Researcher | Gather market data & news | Stock price, news, history |
| Analyst | Fundamental analysis | Metrics, comparisons |
| Advisor | Investment recommendations | (Uses research + analysis) |

**Run it:**
```bash
cd labs/lab-1-stock-analysis
python stock_crew.py
```

### Lab 2: Data Analysis Pipeline

Build a 4-agent data analysis pipeline:

| Agent | Role | Tools |
|-------|------|-------|
| Collector | Load & inspect data | CSV loader, quality report |
| Cleaner | Assess data quality | Quality metrics, value counts |
| Analyst | Statistical analysis | Stats, correlations, groupby |
| Reporter | Executive summary | (Uses all prior analysis) |

**Run it:**
```bash
cd labs/lab-2-data-analysis
python data_crew.py --file sample_data.csv --question "What drives churn?"
```

---

## 🔑 Key Concepts

### The Agent Loop

```
        ┌─────────────┐
        │   OBSERVE   │ ← Perceive environment
        └──────┬──────┘
               ▼
        ┌─────────────┐
        │    THINK    │ ← Reason about action
        └──────┬──────┘
               ▼
        ┌─────────────┐
        │     ACT     │ ← Execute tool or respond
        └──────┬──────┘
               │
               └──────────→ Repeat until goal achieved
```

### Agent vs Workflow

| Aspect | Workflow | Agent |
|--------|----------|-------|
| Flow | Fixed steps | Dynamic decisions |
| Errors | Strict handling | Self-correction |
| Flexibility | Limited | High |
| Best for | Predictable tasks | Variable tasks |

### Multi-Agent Patterns

| Pattern | Structure | Best For |
|---------|-----------|----------|
| Sequential | A → B → C | Pipelines |
| Hierarchical | Manager + Workers | Complex projects |
| Debate | For vs Against + Judge | Decisions |

---

## 💡 Best Practices

1. **Start with one agent** - Add complexity only when needed
2. **Specific roles beat generic** - "Senior Analyst" > "Helper"
3. **Clear tool descriptions** - The LLM reads them to decide usage
4. **Handle errors gracefully** - Return error messages, don't crash
5. **Test incrementally** - Verify each agent before combining

---

## 🔧 Troubleshooting

### API Key Issues
```python
import os
os.environ["OPENAI_API_KEY"] = "sk-..."
```

### Rate Limits
- Use GPT-3.5 instead of GPT-4
- Set `max_rpm=10` in crew

### Agent Loops Forever
- Set `max_iter=10` on agent
- Make goal more specific

### Wrong Tool Selected
- Make descriptions more distinct
- Reduce number of similar tools

---

## 📚 Additional Resources

- [CrewAI Documentation](https://docs.crewai.com/)
- [LangChain Agents](https://python.langchain.com/docs/modules/agents/)
- [ReAct Paper](https://arxiv.org/abs/2210.03629)
- [OpenAI Function Calling](https://platform.openai.com/docs/guides/function-calling)

---