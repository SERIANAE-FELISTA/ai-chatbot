"""Intent-recognition chatbot: TF-IDF features + logistic regression."""
import json
import random
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

INTENTS = json.loads(Path(__file__).with_name("intents.json").read_text())
FALLBACK = "Sorry, I didn't understand that. Try asking about courses, fees or admission."

texts = [t for intent in INTENTS.values() for t in intent["examples"]]
labels = [name for name, intent in INTENTS.items() for _ in intent["examples"]]
model = make_pipeline(
    TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)),
    LogisticRegression(C=10, max_iter=1000),
).fit(texts, labels)


def predict_intent(message, threshold=0.3):
    probs = model.predict_proba([message.lower()])[0]
    best = probs.argmax()
    return model.classes_[best] if probs[best] >= threshold else None


def reply(message):
    intent = predict_intent(message)
    return random.choice(INTENTS[intent]["responses"]) if intent else FALLBACK


if __name__ == "__main__":
    print("Chatbot ready. Type 'quit' to stop.")
    while (message := input("You: ").strip()).lower() != "quit":
        print("Bot:", reply(message))
