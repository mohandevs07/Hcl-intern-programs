import nltk
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.corpus import wordnet

# Download required resources
nltk.download("wordnet")
nltk.download("omw-1.4")

# Sample words
words = [
    "playing",
    "played",
    "plays",
    "studies",
    "studying",
    "running",
    "better",
    "cars"
]

# Initialize stemmer and lemmatizer
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

print("Original Word\tStemming\tLemmatization")
print("-" * 55)

for word in words:

    stemmed = stemmer.stem(word)
    lemmatized = lemmatizer.lemmatize(word)

    print(f"{word}\t\t{stemmed}\t\t{lemmatized}")

# Lemmatization with verb information
print("\nVerb Lemmatization:")

for word in ["playing", "played", "running", "studying"]:

    result = lemmatizer.lemmatize(word, pos=wordnet.VERB)

    print(word, "->", result)