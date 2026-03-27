from summarizer import summarize_text
from preprocessing import clean_text

test_text = """
The Federal Reserve kept interest rates unchanged on Wednesday but signaled that it still expects to cut rates once before the end of the year. 
Inflation has eased over the past year but remains elevated, according to the central bank's post-meeting statement. 
The decision followed a two-day meeting of the Federal Open Market Committee. 
In its new quarterly economic projections, the Fed lowered its outlook for rate cuts this year to a single quarter-percentage-point reduction. 
Previously, in March, it had projected three cuts.
"""

print(f"Input length: {len(test_text)}")
cleaned = clean_text(test_text)
print(f"Cleaned text: {cleaned[:100]}...")

summary = summarize_text(cleaned)
print(f"Summary: {summary}")
print(f"Summary length: {len(summary)}")

if summary and len(summary) < len(test_text) and summary != cleaned:
    print("SUCCESS: Summary is different and shorter than input.")
else:
    print("FAILURE: Summary is identical or longer than input.")
