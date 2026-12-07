import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

# Download required NLTK resources
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")

# Sample text
text = """
Natural Language Processing helps computers understand
human language. It is used in chatbots and text analysis.
"""

print("Original Text:\n", text)

# Tokenization
tokens = word_tokenize(text.lower())

print("\nTokens:")
print(tokens)

# Stop-word removal
stop_words = set(stopwords.words("english"))

filtered_words = [
    word for word in tokens
    if word.isalpha() and word not in stop_words
]

print("\nAfter Stop-word Removal:")
print(filtered_words)