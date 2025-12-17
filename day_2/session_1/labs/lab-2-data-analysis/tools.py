"""
Custom Tools for Data Analysis Crew

These tools provide data manipulation capabilities to the agents.
"""

import pandas as pd
import numpy as np
from crewai.tools import tool
from typing import Optional
import json


# Global DataFrame storage (for session persistence)
_dataframes = {}


@tool("Load CSV Data")
def load_csv_data(filepath: str) -> dict:
    """
    Load a CSV file and return basic information about it.
    
    Args:
        filepath: Path to the CSV file
        
    Returns:
        Dictionary with shape, columns, types, and sample rows
    """
    try:
        df = pd.read_csv(filepath)
        _dataframes['current'] = df
        
        return {
            "success": True,
            "filepath": filepath,
            "shape": {"rows": len(df), "columns": len(df.columns)},
            "columns": list(df.columns),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "sample_rows": df.head(3).to_dict('records'),
            "memory_usage_mb": round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2)
        }
    except FileNotFoundError:
        return {"success": False, "error": f"File not found: {filepath}"}
    except Exception as e:
        return {"success": False, "error": str(e)}


@tool("Get Data Quality Report")
def get_data_quality_report(column: Optional[str] = None) -> dict:
    """
    Generate a data quality report for the loaded dataset.
    
    Args:
        column: Optional - specific column to analyze. If None, analyzes all.
        
    Returns:
        Dictionary with missing values, duplicates, and type issues
    """
    if 'current' not in _dataframes:
        return {"error": "No data loaded. Use load_csv_data first."}
    
    df = _dataframes['current']
    
    if column and column not in df.columns:
        return {"error": f"Column '{column}' not found"}
    
    cols_to_check = [column] if column else df.columns
    
    report = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "columns": {}
    }
    
    for col in cols_to_check:
        col_data = df[col]
        
        report["columns"][col] = {
            "dtype": str(col_data.dtype),
            "missing_count": int(col_data.isnull().sum()),
            "missing_percent": round(col_data.isnull().sum() / len(df) * 100, 2),
            "unique_values": int(col_data.nunique()),
            "unique_percent": round(col_data.nunique() / len(df) * 100, 2)
        }
        
        # Additional checks for specific types
        if col_data.dtype == 'object':
            report["columns"][col]["sample_values"] = list(col_data.dropna().unique()[:5])
        elif np.issubdtype(col_data.dtype, np.number):
            report["columns"][col]["min"] = float(col_data.min()) if not col_data.isnull().all() else None
            report["columns"][col]["max"] = float(col_data.max()) if not col_data.isnull().all() else None
            report["columns"][col]["mean"] = float(col_data.mean()) if not col_data.isnull().all() else None
    
    return report


@tool("Get Statistical Summary")
def get_statistical_summary(columns: Optional[str] = None) -> dict:
    """
    Get statistical summary for numerical columns.
    
    Args:
        columns: Comma-separated column names. If None, all numerical columns.
        
    Returns:
        Dictionary with mean, median, std, quartiles for each column
    """
    if 'current' not in _dataframes:
        return {"error": "No data loaded. Use load_csv_data first."}
    
    df = _dataframes['current']
    
    if columns:
        cols = [c.strip() for c in columns.split(',')]
    else:
        cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if not cols:
        return {"error": "No numerical columns found"}
    
    summary = {}
    
    for col in cols:
        if col not in df.columns:
            summary[col] = {"error": f"Column not found"}
            continue
            
        if not np.issubdtype(df[col].dtype, np.number):
            summary[col] = {"error": f"Not a numerical column"}
            continue
        
        data = df[col].dropna()
        
        summary[col] = {
            "count": int(len(data)),
            "mean": round(float(data.mean()), 4),
            "median": round(float(data.median()), 4),
            "std": round(float(data.std()), 4),
            "min": round(float(data.min()), 4),
            "max": round(float(data.max()), 4),
            "q25": round(float(data.quantile(0.25)), 4),
            "q75": round(float(data.quantile(0.75)), 4),
            "skewness": round(float(data.skew()), 4)
        }
    
    return summary


@tool("Get Value Counts")
def get_value_counts(column: str, top_n: int = 10) -> dict:
    """
    Get value counts for a categorical column.
    
    Args:
        column: Column name to analyze
        top_n: Number of top values to return (default 10)
        
    Returns:
        Dictionary with value counts and percentages
    """
    if 'current' not in _dataframes:
        return {"error": "No data loaded. Use load_csv_data first."}
    
    df = _dataframes['current']
    
    if column not in df.columns:
        return {"error": f"Column '{column}' not found"}
    
    counts = df[column].value_counts().head(top_n)
    total = len(df)
    
    return {
        "column": column,
        "total_values": total,
        "unique_values": int(df[column].nunique()),
        "top_values": {
            str(k): {
                "count": int(v),
                "percent": round(v / total * 100, 2)
            }
            for k, v in counts.items()
        }
    }


@tool("Get Correlation Analysis")
def get_correlation_analysis(target_column: Optional[str] = None) -> dict:
    """
    Calculate correlations between numerical columns.
    
    Args:
        target_column: If specified, show correlations with this column only
        
    Returns:
        Dictionary with correlation coefficients
    """
    if 'current' not in _dataframes:
        return {"error": "No data loaded. Use load_csv_data first."}
    
    df = _dataframes['current']
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_cols) < 2:
        return {"error": "Need at least 2 numerical columns for correlation"}
    
    corr_matrix = df[numeric_cols].corr()
    
    if target_column:
        if target_column not in numeric_cols:
            return {"error": f"Column '{target_column}' not found or not numerical"}
        
        correlations = corr_matrix[target_column].drop(target_column).sort_values(ascending=False)
        
        return {
            "target": target_column,
            "correlations": {
                col: round(float(val), 4)
                for col, val in correlations.items()
            }
        }
    else:
        # Return strongest correlations (excluding self-correlations)
        pairs = []
        for i, col1 in enumerate(numeric_cols):
            for col2 in numeric_cols[i+1:]:
                pairs.append({
                    "pair": f"{col1} & {col2}",
                    "correlation": round(float(corr_matrix.loc[col1, col2]), 4)
                })
        
        pairs.sort(key=lambda x: abs(x['correlation']), reverse=True)
        
        return {
            "strongest_correlations": pairs[:10]
        }


@tool("Group By Analysis")
def group_by_analysis(group_column: str, agg_column: str, agg_function: str = "mean") -> dict:
    """
    Perform group by analysis.
    
    Args:
        group_column: Column to group by
        agg_column: Column to aggregate
        agg_function: Aggregation function (mean, sum, count, median, min, max)
        
    Returns:
        Dictionary with grouped results
    """
    if 'current' not in _dataframes:
        return {"error": "No data loaded. Use load_csv_data first."}
    
    df = _dataframes['current']
    
    if group_column not in df.columns:
        return {"error": f"Group column '{group_column}' not found"}
    if agg_column not in df.columns:
        return {"error": f"Aggregation column '{agg_column}' not found"}
    
    agg_funcs = {
        'mean': 'mean',
        'sum': 'sum', 
        'count': 'count',
        'median': 'median',
        'min': 'min',
        'max': 'max'
    }
    
    if agg_function not in agg_funcs:
        return {"error": f"Invalid aggregation function. Use: {list(agg_funcs.keys())}"}
    
    try:
        result = df.groupby(group_column)[agg_column].agg(agg_funcs[agg_function])
        result = result.sort_values(ascending=False)
        
        return {
            "group_column": group_column,
            "agg_column": agg_column,
            "function": agg_function,
            "results": {
                str(k): round(float(v), 4) if isinstance(v, (int, float, np.number)) else v
                for k, v in result.head(15).items()
            }
        }
    except Exception as e:
        return {"error": str(e)}


@tool("Clean Data")
def clean_data_operation(operation: str, column: str, value: Optional[str] = None) -> dict:
    """
    Perform a data cleaning operation.
    
    Args:
        operation: One of: fill_mean, fill_median, fill_mode, fill_value, drop_nulls, drop_duplicates
        column: Column to clean (use 'all' for row-level operations)
        value: Value to fill (only for fill_value operation)
        
    Returns:
        Dictionary with operation result
    """
    if 'current' not in _dataframes:
        return {"error": "No data loaded. Use load_csv_data first."}
    
    df = _dataframes['current'].copy()
    original_rows = len(df)
    
    try:
        if operation == "fill_mean":
            if column not in df.columns:
                return {"error": f"Column '{column}' not found"}
            df[column] = df[column].fillna(df[column].mean())
            
        elif operation == "fill_median":
            if column not in df.columns:
                return {"error": f"Column '{column}' not found"}
            df[column] = df[column].fillna(df[column].median())
            
        elif operation == "fill_mode":
            if column not in df.columns:
                return {"error": f"Column '{column}' not found"}
            df[column] = df[column].fillna(df[column].mode()[0])
            
        elif operation == "fill_value":
            if column not in df.columns:
                return {"error": f"Column '{column}' not found"}
            df[column] = df[column].fillna(value)
            
        elif operation == "drop_nulls":
            if column == "all":
                df = df.dropna()
            else:
                df = df.dropna(subset=[column])
                
        elif operation == "drop_duplicates":
            df = df.drop_duplicates()
            
        else:
            return {"error": f"Unknown operation: {operation}"}
        
        _dataframes['current'] = df
        
        return {
            "success": True,
            "operation": operation,
            "column": column,
            "rows_before": original_rows,
            "rows_after": len(df),
            "rows_affected": original_rows - len(df) if operation.startswith("drop") else "N/A"
        }
        
    except Exception as e:
        return {"error": str(e)}

