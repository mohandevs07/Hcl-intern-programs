
import mlflow
import mlflow.sklearn

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Configure MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("Sentiment_Classification")

# Sample dataset
texts = [
    "This product is excellent",
    "I love this product",
    "Very useful and amazing",
    "Fantastic quality",
    "I am very satisfied",
    "Excellent purchase",
    "This is wonderful",
    "Really happy with it",
    "This product is terrible",
    "I hate this product",
    "Very poor quality",
    "Completely useless",
    "I am disappointed",
    "Worst purchase ever",
    "Not worth the money",
    "Very bad experience"
]

labels = [
    1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0
]

X_train, X_test, y_train, y_test = train_test_split(
    texts,
    labels,
    test_size=0.25,
    random_state=42,
    stratify=labels
)

# Create ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Start MLflow experiment
with mlflow.start_run():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    # Log parameters
    mlflow.log_param("algorithm", "LogisticRegression")
    mlflow.log_param("vectorizer", "TF-IDF")
    mlflow.log_param("test_size", 0.25)

    # Log metrics
    mlflow.log_metric("accuracy", accuracy)

    # Log and register model
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="sentiment_model",
        registered_model_name="SentimentClassifier"
    )

    print("Experiment completed!")
    print("Accuracy:", accuracy)

print("\nMLflow tracking completed!")
print("Open MLflow dashboard using:")
print("mlflow ui")
