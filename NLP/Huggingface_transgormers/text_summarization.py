from transformers import pipeline

summarizer = pipeline(
    "summarization",
    model="facebook/bart-large-cnn"
)

text = """
Artificial Intelligence is transforming healthcare,
education, finance, and many other industries...
"""

summary = summarizer(
    text,
    max_length=60,
    min_length=20
)

print(summary[0]["summary_text"])