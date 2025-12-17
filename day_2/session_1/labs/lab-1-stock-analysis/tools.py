"""
Custom Tools for Stock Analysis Crew

These tools provide real-time financial data to the agents.
"""

import yfinance as yf
from crewai.tools import tool
from typing import Optional


@tool("Get Stock Price")
def get_stock_price(symbol: str) -> dict:
    """
    Get current stock price and basic trading information.
    
    Args:
        symbol: Stock ticker symbol (e.g., AAPL, MSFT, GOOGL)
    
    Returns:
        Dictionary with price, change, volume, and 52-week range
    """
    try:
        stock = yf.Ticker(symbol.upper())
        hist = stock.history(period="1d")
        info = stock.info
        
        if hist.empty:
            return {"error": f"No data found for {symbol}"}
        
        current = hist['Close'].iloc[-1]
        open_price = hist['Open'].iloc[-1]
        
        return {
            "symbol": symbol.upper(),
            "current_price": round(current, 2),
            "open": round(open_price, 2),
            "change": round(current - open_price, 2),
            "change_percent": round((current - open_price) / open_price * 100, 2),
            "volume": int(hist['Volume'].iloc[-1]),
            "52_week_high": info.get('fiftyTwoWeekHigh', 'N/A'),
            "52_week_low": info.get('fiftyTwoWeekLow', 'N/A'),
            "market_cap": info.get('marketCap', 'N/A')
        }
    except Exception as e:
        return {"error": f"Failed to get price for {symbol}: {str(e)}"}


@tool("Get Financial Metrics")
def get_financial_metrics(symbol: str) -> dict:
    """
    Get key financial metrics for fundamental analysis.
    
    Args:
        symbol: Stock ticker symbol
        
    Returns:
        Dictionary with P/E ratio, EPS, margins, debt ratio, etc.
    """
    try:
        stock = yf.Ticker(symbol.upper())
        info = stock.info
        
        return {
            "symbol": symbol.upper(),
            "pe_ratio": info.get('forwardPE', 'N/A'),
            "trailing_pe": info.get('trailingPE', 'N/A'),
            "eps": info.get('trailingEps', 'N/A'),
            "forward_eps": info.get('forwardEps', 'N/A'),
            "revenue": info.get('totalRevenue', 'N/A'),
            "revenue_growth": info.get('revenueGrowth', 'N/A'),
            "profit_margin": info.get('profitMargins', 'N/A'),
            "operating_margin": info.get('operatingMargins', 'N/A'),
            "debt_to_equity": info.get('debtToEquity', 'N/A'),
            "current_ratio": info.get('currentRatio', 'N/A'),
            "return_on_equity": info.get('returnOnEquity', 'N/A'),
            "return_on_assets": info.get('returnOnAssets', 'N/A'),
            "dividend_yield": info.get('dividendYield', 'N/A'),
            "payout_ratio": info.get('payoutRatio', 'N/A'),
            "beta": info.get('beta', 'N/A'),
            "sector": info.get('sector', 'N/A'),
            "industry": info.get('industry', 'N/A')
        }
    except Exception as e:
        return {"error": f"Failed to get metrics for {symbol}: {str(e)}"}


@tool("Get Stock News")
def get_stock_news(symbol: str, max_articles: int = 5) -> list:
    """
    Get recent news articles about a stock.
    
    Args:
        symbol: Stock ticker symbol
        max_articles: Maximum number of articles (default 5, max 10)
        
    Returns:
        List of news articles with title, publisher, and link
    """
    try:
        stock = yf.Ticker(symbol.upper())
        news = stock.news[:min(max_articles, 10)]
        
        if not news:
            return [{"message": f"No recent news found for {symbol}"}]
        
        return [
            {
                "title": article.get('title', 'No title'),
                "publisher": article.get('publisher', 'Unknown'),
                "link": article.get('link', ''),
                "type": article.get('type', 'news')
            }
            for article in news
        ]
    except Exception as e:
        return [{"error": f"Failed to get news for {symbol}: {str(e)}"}]


@tool("Get Historical Prices")
def get_historical_prices(symbol: str, period: str = "1mo") -> dict:
    """
    Get historical price data for trend analysis.
    
    Args:
        symbol: Stock ticker symbol
        period: Time period - 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y
        
    Returns:
        Dictionary with price statistics over the period
    """
    try:
        stock = yf.Ticker(symbol.upper())
        hist = stock.history(period=period)
        
        if hist.empty:
            return {"error": f"No historical data for {symbol}"}
        
        closes = hist['Close']
        
        return {
            "symbol": symbol.upper(),
            "period": period,
            "start_price": round(closes.iloc[0], 2),
            "end_price": round(closes.iloc[-1], 2),
            "change_percent": round((closes.iloc[-1] - closes.iloc[0]) / closes.iloc[0] * 100, 2),
            "high": round(closes.max(), 2),
            "low": round(closes.min(), 2),
            "average": round(closes.mean(), 2),
            "volatility": round(closes.std(), 2),
            "data_points": len(closes)
        }
    except Exception as e:
        return {"error": f"Failed to get history for {symbol}: {str(e)}"}


@tool("Compare Stocks")
def compare_stocks(symbols: str) -> dict:
    """
    Compare multiple stocks on key metrics.
    
    Args:
        symbols: Comma-separated list of ticker symbols (e.g., "AAPL,MSFT,GOOGL")
        
    Returns:
        Dictionary with comparison data for all stocks
    """
    symbol_list = [s.strip().upper() for s in symbols.split(',')][:5]
    comparison = {}
    
    for symbol in symbol_list:
        try:
            stock = yf.Ticker(symbol)
            info = stock.info
            hist = stock.history(period="1d")
            
            comparison[symbol] = {
                "price": round(hist['Close'].iloc[-1], 2) if not hist.empty else 'N/A',
                "pe_ratio": info.get('forwardPE', 'N/A'),
                "market_cap": info.get('marketCap', 'N/A'),
                "dividend_yield": info.get('dividendYield', 'N/A'),
                "52w_change": info.get('52WeekChange', 'N/A'),
                "sector": info.get('sector', 'N/A')
            }
        except:
            comparison[symbol] = {"error": "Failed to fetch data"}
    
    return comparison

