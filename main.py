import os
import sys
import joblib

# Add src folder to system path
sys.path.append("src")

from preprocess import clean_text
from train import model  # we will modify train.py slightly
from predict import predict_review


MODEL_PATH = "models/sentiment_model.pkl"
VECTORIZER_PATH = "models/vectorizer.pkl"


def main():
    # Check if model already exists
    if not os.path.exists(MODEL_PATH):
        print("Model not found. Training model...")
        model()
        print("Training completed!\n")

    print("Movie Review Sentiment Analysis")
    print("----------------------------------")

    while True:
        review = input("\nEnter a movie review (or type 'exit' to quit): ")

        if review.lower() == "exit":
            print("Exiting program...")
            break

        result = predict_review(review)
        print("Prediction:", result)


if __name__ == "__main__":
    main()