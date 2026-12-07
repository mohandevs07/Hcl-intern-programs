
import nltk
import numpy as np
import scipy.linalg
import matplotlib.pyplot as plt

from nltk.tokenize import word_tokenize
from sklearn.manifold import TSNE

# Compatibility fix for Gensim and newer SciPy
if not hasattr(scipy.linalg, "triu"):
    scipy.linalg.triu = np.triu

from gensim.models import Word2Vec

# Download NLTK resources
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

# Tokenize text
tokenized_sentences = [
    word_tokenize(sentence.lower())
    for sentence in sentences
]

# Train Word2Vec
model = Word2Vec(
    sentences=tokenized_sentences,
    vector_size=50,
    window=5,
    min_count=1,
    workers=1,
    epochs=100,
    seed=42
)

# Get words and their vectors
words = model.wv.index_to_key

vectors = np.array([
    model.wv[word] for word in words
])

print("Total words:", len(words))

# Reduce vectors to 2 dimensions
tsne = TSNE(
    n_components=2,
    perplexity=min(5, len(words) - 1),
    random_state=42,
    init="random",
    learning_rate="auto"
)

reduced_vectors = tsne.fit_transform(vectors)

# Visualize embeddings
plt.figure(figsize=(12, 8))

plt.scatter(
    reduced_vectors[:, 0],
    reduced_vectors[:, 1]
)

for i, word in enumerate(words):
    plt.annotate(
        word,
        (reduced_vectors[i, 0], reduced_vectors[i, 1]),
        fontsize=9
    )

plt.title("Word2Vec Embeddings Using t-SNE")
plt.xlabel("t-SNE Dimension 1")
plt.ylabel("t-SNE Dimension 2")

plt.grid(True)
plt.tight_layout()

# Save visualization
plt.savefig("word_embeddings_tsne.png", dpi=300)

plt.show()

print("\nEmbedding visualization saved successfully!")