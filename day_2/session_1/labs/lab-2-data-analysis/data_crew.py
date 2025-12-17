"""
Data Analysis Pipeline Crew

A multi-agent system for automated data analysis using CrewAI.

Agents:
1. Data Collector - Loads and inspects data
2. Data Cleaner - Identifies and fixes quality issues
3. Data Analyst - Performs statistical analysis
4. Report Writer - Creates executive summary

Usage:
    python data_crew.py --file data.csv --question "What drives sales?"
"""

import os
import argparse
from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI

# Import custom tools
from tools import (
    load_csv_data,
    get_data_quality_report,
    get_statistical_summary,
    get_value_counts,
    get_correlation_analysis,
    group_by_analysis,
    clean_data_operation
)


# =============================================================================
# CONFIGURATION
# =============================================================================

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("Please set OPENAI_API_KEY environment variable")

llm = ChatOpenAI(model="gpt-4", temperature=0.3)  # Lower temp for analysis


# =============================================================================
# AGENTS
# =============================================================================

collector = Agent(
    role="Data Collection Specialist",
    goal="Load and thoroughly inspect data to understand its structure and contents",
    backstory="""You are a data engineer with expertise in data ingestion.
    You've worked with thousands of datasets and can quickly identify the
    structure, types, and potential issues in any data. You're methodical
    and always provide a complete picture of what the data contains.""",
    tools=[
        load_csv_data,
        get_data_quality_report
    ],
    llm=llm,
    verbose=True,
    max_iter=5
)

cleaner = Agent(
    role="Data Quality Engineer",
    goal="Identify data quality issues and determine the best cleaning strategy",
    backstory="""You are an expert in data quality and cleaning. You've 
    fixed data issues in enterprise systems handling millions of records.
    You understand the tradeoffs between different cleaning approaches.
    You always explain why you choose a particular cleaning method.""",
    tools=[
        get_data_quality_report,
        get_value_counts,
        clean_data_operation
    ],
    llm=llm,
    verbose=True,
    max_iter=8
)

analyst = Agent(
    role="Senior Data Analyst",
    goal="Extract meaningful insights and answer the business question",
    backstory="""You are a senior data analyst with a PhD in Statistics.
    You've published papers on data analysis methods. You know when to use
    which statistical technique. You focus on actionable insights, not just
    numbers. You always validate your findings and note limitations.""",
    tools=[
        get_statistical_summary,
        get_value_counts,
        get_correlation_analysis,
        group_by_analysis
    ],
    llm=llm,
    verbose=True,
    max_iter=10
)

reporter = Agent(
    role="Business Intelligence Reporter",
    goal="Create clear, actionable reports for business stakeholders",
    backstory="""You are a BI expert who translates data findings into
    business language. You've presented to C-suite executives at Fortune 500
    companies. You know what decision-makers care about: clear insights,
    actionable recommendations, and honest limitations.""",
    llm=llm,
    verbose=True,
    max_iter=5
)


# =============================================================================
# TASKS
# =============================================================================

def create_tasks(filepath: str, question: str):
    """Create tasks for the data analysis pipeline."""
    
    collection_task = Task(
        description=f"""
        Load and inspect the data file: {filepath}
        
        Your tasks:
        1. Load the CSV file using the load_csv_data tool
        2. Report the basic structure (rows, columns, types)
        3. Get a data quality report
        4. Identify any obvious issues (missing values, strange types)
        5. Summarize what data we have to work with
        
        Be thorough. The next agent depends on your assessment.
        """,
        expected_output="""
        Data Inspection Report:
        
        ## Dataset Overview
        - File: [filename]
        - Rows: X
        - Columns: Y
        
        ## Column Summary
        [List each column with type and description]
        
        ## Initial Quality Assessment
        - Missing values: [summary]
        - Potential issues: [list]
        
        ## Data Available for Analysis
        [Summary of what we can analyze]
        """,
        agent=collector
    )
    
    cleaning_task = Task(
        description="""
        Based on the data inspection, clean the data for analysis.
        
        Your tasks:
        1. Review the quality issues identified
        2. For each issue, decide the best cleaning approach:
           - Missing values: fill with mean/median/mode or drop?
           - Duplicates: keep or remove?
           - Outliers: flag but keep, or remove?
        3. Execute necessary cleaning operations
        4. Verify the cleaning worked
        5. Document what you changed and why
        
        Be conservative - don't throw away data unless necessary.
        Explain your choices.
        """,
        expected_output="""
        Data Cleaning Report:
        
        ## Issues Found
        [List from inspection]
        
        ## Cleaning Actions Taken
        1. [Action 1]: [Reason]
        2. [Action 2]: [Reason]
        
        ## Data Quality After Cleaning
        - Rows before: X
        - Rows after: Y
        - Missing values remaining: Z
        
        ## Limitations
        [Any caveats about the cleaning]
        """,
        agent=cleaner,
        context=[collection_task]
    )
    
    analysis_task = Task(
        description=f"""
        Analyze the cleaned data to answer the question:
        "{question}"
        
        Your analysis should include:
        
        1. DESCRIPTIVE STATISTICS
           - Summary statistics for key variables
           - Distribution insights
        
        2. RELATIONSHIP ANALYSIS
           - Correlations relevant to the question
           - Group comparisons
        
        3. KEY FINDINGS
           - What patterns answer the question?
           - What's statistically significant?
        
        4. CAVEATS
           - Sample size limitations
           - Correlation vs causation
           - Data quality impacts
        
        Focus on answering the specific question, not just generic analysis.
        Use the right statistical tools for the job.
        """,
        expected_output=f"""
        Statistical Analysis Report
        
        ## Question: {question}
        
        ## Key Metrics
        [Relevant statistics]
        
        ## Correlation Analysis
        [Key relationships]
        
        ## Group Comparisons
        [Relevant breakdowns]
        
        ## Findings
        1. [Finding 1 with evidence]
        2. [Finding 2 with evidence]
        3. [Finding 3 with evidence]
        
        ## Limitations
        [Honest caveats]
        """,
        agent=analyst,
        context=[collection_task, cleaning_task]
    )
    
    report_task = Task(
        description=f"""
        Create an executive summary based on all previous analysis.
        
        The audience is business executives who need to make decisions.
        They don't have time for technical details.
        
        Question they want answered: "{question}"
        
        Your report should include:
        1. ONE-SENTENCE ANSWER to the question
        2. 3-5 KEY INSIGHTS (bullet points)
        3. RECOMMENDED ACTIONS (what should they do?)
        4. DATA CONFIDENCE (how reliable is this analysis?)
        
        Keep it under 1 page. Use plain language. No jargon.
        """,
        expected_output=f"""
        # Executive Summary
        
        **Question:** {question}
        
        ## Bottom Line
        [One clear sentence answering the question]
        
        ## Key Insights
        1. [Insight 1]
        2. [Insight 2]
        3. [Insight 3]
        
        ## Recommended Actions
        1. [Action 1]
        2. [Action 2]
        
        ## Data Confidence
        [High/Medium/Low] - [Brief explanation]
        
        ---
        *Analysis based on [X] records from [source]*
        """,
        agent=reporter,
        context=[collection_task, cleaning_task, analysis_task],
        output_file="executive_summary.md"
    )
    
    return [collection_task, cleaning_task, analysis_task, report_task]


# =============================================================================
# CREW
# =============================================================================

def create_crew(filepath: str, question: str):
    """Create and return the data analysis crew."""
    
    tasks = create_tasks(filepath, question)
    
    return Crew(
        agents=[collector, cleaner, analyst, reporter],
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
        memory=True
    )


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def analyze_data(filepath: str, question: str) -> str:
    """
    Run the data analysis pipeline.
    
    Args:
        filepath: Path to CSV file
        question: Business question to answer
        
    Returns:
        Executive summary as string
    """
    print(f"\n{'='*60}")
    print("DATA ANALYSIS PIPELINE")
    print(f"{'='*60}")
    print(f"File: {filepath}")
    print(f"Question: {question}")
    print(f"{'='*60}\n")
    
    crew = create_crew(filepath, question)
    result = crew.kickoff()
    
    print(f"\n{'='*60}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*60}")
    
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Data Analysis Pipeline")
    parser.add_argument("--file", "-f", required=True, help="Path to CSV file")
    parser.add_argument("--question", "-q", required=True, help="Business question to answer")
    
    args = parser.parse_args()
    
    result = analyze_data(args.file, args.question)
    print("\n" + str(result))

