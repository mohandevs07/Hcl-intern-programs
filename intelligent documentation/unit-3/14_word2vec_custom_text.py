import nltk
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize

nltk.download("punkt")
nltk.download("punkt_tab")

# Custom text corpus
sentences = [
    "machine learning helps computers learn",
    "deep learning is a part of machine learning",
    "natural language processing understands human language",
    "computers process text using natural language processing",
    "artificial intelligence makes machines intelligent",
    "machine learning uses data for prediction",
    "deep learning uses neural networks",
    "text processing is useful in language applications",
    "artificial intelligence uses machine learning",
    "neural networks are used in deep learning"
]

# Tokenize sentences
tokenized_sentences = [
    word_tokenize(sentence.lower())
    for sentence in sentences
]

print("Tokenized Corpus:")
for sentence in tokenized_sentences:
    print(sentence)

# Train Word2Vec model
model = Word2Vec(
    sentences=tokenized_sentences,
    vector_size=100,
    window=5,
    min_count=1,
    workers=1,
    epochs=100,
    seed=42
)

# Display vocabulary
print("\nVocabulary:")
print(list(model.wv.index_to_key))

# Display word vector
word = "machine"

print("\nWord Vector for:", word)
print(model.wv[word])

# Find similar words
print("\nWords similar to 'machine':")

for similar_word, score in model.wv.most_similar("machine", topn=5):
    print(similar_word, ":", round(score, 4))

# Save model
model.save("word2vec_custom.model")

print("\nWord2Vec model saved successfully!")