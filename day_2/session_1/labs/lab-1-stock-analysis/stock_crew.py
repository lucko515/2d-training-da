"""
Stock Analysis Crew

A multi-agent system for comprehensive stock analysis using CrewAI.

Agents:
1. Researcher - Gathers market data and news
2. Analyst - Performs fundamental analysis
3. Advisor - Provides investment recommendations

Usage:
    python stock_crew.py
"""

import os
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool
from langchain_openai import ChatOpenAI

# Import custom tools
from tools import (
    get_stock_price,
    get_financial_metrics,
    get_stock_news,
    get_historical_prices,
    compare_stocks
)


# =============================================================================
# CONFIGURATION
# =============================================================================

# Ensure API key is set
if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("Please set OPENAI_API_KEY environment variable")

# Initialize LLM
llm = ChatOpenAI(
    model="gpt-4",  # or "gpt-3.5-turbo" for lower cost
    temperature=0.7
)

# Optional: Web search tool (requires SERPER_API_KEY)
# search_tool = SerperDevTool()


# =============================================================================
# AGENTS
# =============================================================================

researcher = Agent(
    role="Senior Market Researcher",
    goal="Gather comprehensive, accurate data about stocks and market conditions",
    backstory="""You are a senior market researcher with 15 years of experience
    at a top investment bank. You have access to real-time market data and news.
    You're known for your thorough, unbiased data gathering. You always verify
    information from multiple sources and clearly distinguish facts from opinions.""",
    tools=[
        get_stock_price,
        get_stock_news,
        get_historical_prices,
        compare_stocks
    ],
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=10
)

analyst = Agent(
    role="Senior Financial Analyst",
    goal="Perform rigorous fundamental analysis to determine fair value and investment quality",
    backstory="""You are a CFA charterholder with 12 years of experience in 
    equity research. You've covered tech stocks at Goldman Sachs and Morgan Stanley.
    You're known for your disciplined, numbers-driven approach. You always consider
    both bull and bear cases. You never let emotions influence your analysis.""",
    tools=[
        get_stock_price,
        get_financial_metrics,
        get_historical_prices
    ],
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=10
)

advisor = Agent(
    role="Investment Advisor",
    goal="Provide clear, actionable investment recommendations suitable for individual investors",
    backstory="""You are a registered investment advisor with a fiduciary duty
    to your clients. You've helped hundreds of individual investors make smart
    decisions. You translate complex analysis into clear recommendations.
    You always consider risk tolerance and never give advice without appropriate
    disclaimers. You believe in long-term investing over speculation.""",
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=5
)


# =============================================================================
# TASKS
# =============================================================================

research_task = Task(
    description="""
    Conduct comprehensive research on {company} (ticker: {symbol}).
    
    Your research must include:
    
    1. CURRENT MARKET DATA
       - Current stock price and today's change
       - 52-week high and low
       - Market capitalization
    
    2. RECENT PERFORMANCE
       - 1-month price performance
       - 3-month price performance
       - Price volatility
    
    3. RECENT NEWS
       - At least 3 recent news items
       - Key developments affecting the stock
       - Any analyst upgrades/downgrades
    
    4. COMPETITIVE CONTEXT
       - Compare to 2-3 key competitors
       - Relative valuation
    
    Be thorough and factual. Cite your data sources.
    """,
    expected_output="""
    A comprehensive research report with the following sections:
    
    ## Market Overview
    - Current price, change, range
    - Market cap and volume
    
    ## Recent Performance  
    - Price trends over 1m, 3m
    - Key price levels
    
    ## News Summary
    - 3-5 recent headlines with brief summaries
    
    ## Competitive Position
    - Comparison table with key competitors
    
    ## Key Observations
    - 3-5 bullet points of important findings
    """,
    agent=researcher,
    output_file="research_report.md"
)

analysis_task = Task(
    description="""
    Based on the research provided, perform a thorough fundamental analysis
    of {company} ({symbol}).
    
    Your analysis must include:
    
    1. VALUATION ANALYSIS
       - P/E ratio vs industry average
       - PEG ratio assessment
       - Price to sales, price to book
       - Is the stock overvalued, fairly valued, or undervalued?
    
    2. FINANCIAL HEALTH
       - Debt levels (debt-to-equity)
       - Cash flow quality
       - Current ratio / liquidity
       - Profitability margins
    
    3. GROWTH ASSESSMENT
       - Revenue growth rate
       - Earnings growth trajectory
       - Sustainability of growth
    
    4. RISK ANALYSIS
       - Beta and volatility
       - Key business risks
       - Competitive threats
       - Macro/industry risks
    
    5. BULL VS BEAR CASE
       - 3 reasons to be bullish
       - 3 reasons to be bearish
    
    Be quantitative. Use actual numbers. Show your reasoning.
    """,
    expected_output="""
    A detailed analysis report with:
    
    ## Valuation Assessment
    - Key ratios with industry comparison
    - Valuation conclusion
    
    ## Financial Health Score
    - Metrics table
    - Assessment (Strong/Adequate/Weak)
    
    ## Growth Analysis
    - Historical and projected growth
    - Growth quality assessment
    
    ## Risk Factors
    - Prioritized list of risks
    
    ## Bull vs Bear
    - Bull case: 3 points
    - Bear case: 3 points
    
    ## Analysis Summary
    - Overall assessment
    - Quality score (1-10)
    """,
    agent=analyst,
    context=[research_task],
    output_file="analysis_report.md"
)

recommendation_task = Task(
    description="""
    Based on the research and analysis provided, formulate a clear
    investment recommendation for {company} ({symbol}).
    
    Your recommendation must include:
    
    1. CLEAR RATING
       - BUY, HOLD, or SELL
       - Confidence level (High/Medium/Low)
    
    2. PRICE TARGET
       - 12-month price target
       - Upside/downside from current price
       - How you arrived at this target
    
    3. KEY THESIS
       - 3-5 bullet points summarizing why
       - The single most important factor
    
    4. RISKS TO THESIS
       - What could go wrong
       - What would change your mind
    
    5. ACTION GUIDANCE
       - Suitable for what type of investor
       - Suggested position size (% of portfolio)
       - Entry strategy (all at once, dollar-cost average)
    
    6. DISCLAIMERS
       - This is not personalized advice
       - Past performance doesn't guarantee future results
       - Do your own research
    
    Be clear, actionable, and responsible.
    """,
    expected_output="""
    # Investment Recommendation: {symbol}
    
    ## Rating: [BUY/HOLD/SELL]
    **Confidence:** [High/Medium/Low]
    **Current Price:** $X
    **12-Month Target:** $Y
    **Potential Return:** X%
    
    ## Investment Thesis
    [3-5 bullet points]
    
    ## Key Catalyst
    [Single most important factor]
    
    ## Risks
    [What could go wrong]
    
    ## Who Should Consider This
    [Investor profile]
    
    ## Action Plan
    [How to invest]
    
    ---
    **Disclaimers:** This analysis is for informational purposes only 
    and should not be considered personalized investment advice...
    """,
    agent=advisor,
    context=[research_task, analysis_task],
    output_file="recommendation.md"
)


# =============================================================================
# CREW
# =============================================================================

stock_analysis_crew = Crew(
    agents=[researcher, analyst, advisor],
    tasks=[research_task, analysis_task, recommendation_task],
    process=Process.sequential,
    verbose=True,
    memory=True
)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def analyze_stock(company: str, symbol: str) -> str:
    """
    Run the stock analysis crew for a given company.
    
    Args:
        company: Company name (e.g., "Apple Inc.")
        symbol: Stock ticker (e.g., "AAPL")
        
    Returns:
        Final recommendation as string
    """
    print(f"\n{'='*60}")
    print(f"STOCK ANALYSIS CREW: {company} ({symbol})")
    print(f"{'='*60}\n")
    
    result = stock_analysis_crew.kickoff(
        inputs={
            "company": company,
            "symbol": symbol
        }
    )
    
    print(f"\n{'='*60}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*60}")
    
    return result


if __name__ == "__main__":
    # Example: Analyze Apple
    result = analyze_stock("Apple Inc.", "AAPL")
    print("\n" + str(result))

