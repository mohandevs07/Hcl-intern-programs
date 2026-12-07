from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

# Sample review dataset
reviews = [
    "This product is excellent and amazing",
    "I really love this product",
    "Very good quality and useful",
    "The product works perfectly",
    "Fantastic experience and great quality",
    "I am happy with this purchase",
    "Excellent performance and good value",
    "Absolutely wonderful product",
    "Very satisfied with the quality",
    "The product is fantastic",

    "This product is terrible",
    "I hate this product",
    "Very poor quality and useless",
    "The product does not work",
    "Worst experience ever",
    "I am disappointed with this purchase",
    "Bad performance and poor value",
    "Absolutely horrible product",
    "Very dissatisfied with the quality",
    "The product is awful"
]

# Labels: 1 = Positive, 0 = Negative
labels = [
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0
]

# Convert text into TF-IDF features
vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(reviews)
y = labels

print("TF-IDF feature shape:", X.shape)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Train SVM classifier
model = LinearSVC()
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=["Negative", "Positive"],
        zero_division=0
    )
)

# Test with new reviews
new_reviews = [
    "This product is very good",
    "I am unhappy with this terrible product"
]

new_features = vectorizer.transform(new_reviews)

results = model.predict(new_features)

print("\nNew Review Predictions:")

for review, result in zip(new_reviews, results):

    sentiment = "Positive" if result == 1 else "Negative"

    print("Review:", review)
    print("Sentiment:", sentiment)
    print()