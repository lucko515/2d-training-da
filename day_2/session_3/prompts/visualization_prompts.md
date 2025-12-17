# LEGO Visualization Prompts

## The LEGO Method: Bad → Better → Best

---

## Example 1: Sentiment Distribution

### ❌ BAD Prompt

```
Make a chart of sentiment.
```

**Result:** Vague, no context, generic output

---

### 🟡 BETTER Prompt

```
Create a bar chart showing the distribution of sentiments 
(positive, negative, neutral) in the airline Twitter dataset using seaborn.
```

**Result:** Correct chart type, but no styling

---

### ✅ BEST Prompt

```
Create a publication-ready bar chart showing sentiment distribution for airline tweets.

Requirements:
- Use seaborn with a professional color palette (Blues or custom: #E74C3C for negative, #F39C12 for neutral, #27AE60 for positive)
- Add value labels on top of each bar showing both count and percentage
- Title: "Distribution of Customer Sentiment" (bold, size 14)
- X-axis label: "Sentiment Category"
- Y-axis label: "Number of Tweets"  
- Figure size: 10x6 inches
- Add subtle grid on y-axis only
- Remove top and right spines
- Add a subtle shadow/edge to bars
- Save as PNG with 300 DPI

Generate complete Python code with sample data.
```

**Result:** Publication-ready visualization!

---

## Example 2: Sentiment by Airline

### ❌ BAD Prompt

```
Compare airlines.
```

---

### 🟡 BETTER Prompt

```
Create a grouped bar chart comparing sentiment across different airlines using matplotlib.
```

---

### ✅ BEST Prompt

```
Create a grouped bar chart comparing sentiment distribution across airlines.

Data structure:
- Airlines: United, Delta, American, Southwest
- Sentiments: Positive, Negative, Neutral (as percentages)

Requirements:
- Use matplotlib with these colors: 
  - Positive: #2ECC71 (green)
  - Negative: #E74C3C (red)  
  - Neutral: #95A5A6 (gray)
- Group bars by airline
- Add percentage labels on each bar
- Title: "Customer Sentiment by Airline"
- Legend in upper right
- Figure size: 12x7 inches
- Y-axis: 0-100%
- Add horizontal gridlines at 25%, 50%, 75%
- Sort airlines by negative sentiment (worst first)
- Save as 'sentiment_by_airline.png' at 300 DPI

Generate complete Python code.
```

---

## Example 3: Word Cloud

### ❌ BAD Prompt

```
Make a word cloud.
```

---

### 🟡 BETTER Prompt

```
Create a word cloud from negative airline tweets using the wordcloud library.
```

---

### ✅ BEST Prompt

```
Create a visually striking word cloud from negative sentiment airline tweets.

Requirements:
- Use wordcloud library
- Shape: Rectangular (default)
- Color scheme: Reds (matching negative sentiment)
- Background: White
- Maximum words: 100
- Minimum font size: 10
- Figure size: 12x8 inches
- Remove common words: airline names, @mentions, URLs, 'flight', 'airline'
- Title: "Most Common Words in Negative Reviews" (above the cloud)
- Save as 'negative_wordcloud.png' at 300 DPI

Sample negative tweets:
- "worst flight ever delayed cancelled"
- "lost luggage terrible service"
- "rude staff long wait times"

Generate complete Python code.
```

---

## Example 4: Correlation Heatmap

### ❌ BAD Prompt

```
Show correlations.
```

---

### 🟡 BETTER Prompt

```
Create a heatmap showing correlations between numerical features in the dataset.
```

---

### ✅ BEST Prompt

```
Create a correlation heatmap for airline satisfaction survey data.

Features to correlate:
- Overall Satisfaction (1-5)
- Flight Experience (1-5)
- Customer Service (1-5)
- Value for Money (1-5)
- Would Recommend (0-1)
- Flight Delays (minutes)

Requirements:
- Use seaborn heatmap
- Annotate cells with correlation values (2 decimal places)
- Color map: 'RdYlGn' (red=negative, green=positive)
- Center colormap at 0
- Figure size: 10x8 inches
- Title: "Feature Correlation Matrix"
- Rotate x-axis labels 45 degrees
- Add colorbar with label "Correlation Coefficient"
- Mask upper triangle (show lower only)
- Save as 'correlation_heatmap.png' at 300 DPI

Generate complete Python code with sample data.
```

---

## Visualization Prompt Checklist

When crafting your prompt, include:

| Element | Example |
|---------|---------|
| **Library** | "Use seaborn" / "Use matplotlib" |
| **Chart type** | "Bar chart" / "Line plot" / "Heatmap" |
| **Data description** | "Sentiment counts for 3 categories" |
| **Colors** | "Blues palette" / "#E74C3C for negative" |
| **Size** | "Figure size: 10x6 inches" |
| **Labels** | "Title: X, X-axis: Y, Y-axis: Z" |
| **Annotations** | "Add value labels on bars" |
| **Grid** | "Y-axis gridlines only" |
| **Style** | "Remove top/right spines" |
| **Output** | "Save as PNG at 300 DPI" |

---

## Executive Summary Prompts

### ❌ BAD Prompt

```
Summarize the data.
```

---

### ✅ BEST Prompt

```
Based on these sentiment analysis results:

- Total tweets analyzed: 14,640
- Sentiment breakdown: Negative 63%, Neutral 21%, Positive 16%
- Worst airline by sentiment: United (78% negative)
- Best airline by sentiment: Southwest (42% positive)
- Top complaint categories:
  1. Customer Service Issues (32%)
  2. Flight Delays (28%)
  3. Lost Luggage (15%)
- Most praised aspects:
  1. Flight Crew (45% of positive mentions)
  2. Loyalty Programs (25%)
  3. Boarding Process (20%)

Write a 3-paragraph executive summary for airline leadership.

Structure:
- Paragraph 1: Key findings and overall sentiment landscape
- Paragraph 2: Business impact and risk areas
- Paragraph 3: Three specific, actionable recommendations

Tone: Professional but direct. Use specific numbers.
Audience: C-suite executives with limited time.
Length: ~250 words
```

