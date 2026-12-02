"""
Thiranex Cybersecurity Internship - Task 3
Phishing Email Detection Model

Educational ML classifier trained on the included synthetic dataset.
It extracts URL and keyword indicators, trains a TF-IDF + Logistic Regression
model, evaluates it, and can classify a new email supplied by the user.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

URL_RE = re.compile(r"https?://[^\s<>\"]+|www\.[^\s<>\"]+", re.IGNORECASE)
URGENT_WORDS = ["urgent", "immediately", "now", "final warning", "suspended",
                "blocked", "expires", "within 30 minutes", "action required"]
CREDENTIAL_WORDS = ["password", "verify", "login", "sign in", "credentials",
                    "bank details", "card number", "account details"]
REWARD_WORDS = ["won", "winner", "prize", "free", "gift card", "refund"]

def extract_features(subject, body):
    """Create a readable feature summary and add feature tokens to model text."""
    text = f"{subject} {body}".lower()
    urls = URL_RE.findall(text)
    url_count = len(urls)
    urgent_count = sum(text.count(word) for word in URGENT_WORDS)
    credential_count = sum(text.count(word) for word in CREDENTIAL_WORDS)
    reward_count = sum(text.count(word) for word in REWARD_WORDS)
    suspicious_url_count = sum(
        1 for url in urls
        if any(term in url.lower() for term in ["login", "verify", "secure", "claim", "update", "account"])
    )
    tokens = [
        f" URL_COUNT_{min(url_count, 5)} ",
        f" URGENT_COUNT_{min(urgent_count, 5)} ",
        f" CREDENTIAL_COUNT_{min(credential_count, 5)} ",
        f" REWARD_COUNT_{min(reward_count, 5)} ",
        f" SUSPICIOUS_URL_COUNT_{min(suspicious_url_count, 5)} "
    ]
    model_text = text + " " + " ".join(tokens)
    summary = {
        "url_count": url_count,
        "urgent_keyword_count": urgent_count,
        "credential_keyword_count": credential_count,
        "reward_keyword_count": reward_count,
        "suspicious_url_indicator_count": suspicious_url_count,
        "urls_found": urls
    }
    return model_text, summary

def load_dataset(path):
    rows = []
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            combined, _ = extract_features(row["subject"], row["body"])
            rows.append((combined, row["label"].strip().lower()))
    if len(rows) < 10:
        raise ValueError("Dataset is too small. Include at least 10 labelled examples.")
    labels = {label for _, label in rows}
    if labels != {"safe", "phishing"}:
        raise ValueError("Dataset must contain both 'safe' and 'phishing' labels.")
    return [x for x, _ in rows], [y for _, y in rows]

def train_and_evaluate(dataset_path, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    X, y = load_dataset(dataset_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    labels = ["phishing", "safe"]
    matrix = confusion_matrix(y_test, predictions, labels=labels)

    joblib.dump(model, output / "phishing_email_model.joblib")
    (output / "classification_report.txt").write_text(
        classification_report(y_test, predictions, labels=labels, zero_division=0),
        encoding="utf-8"
    )
    with (output / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["actual/predicted"] + labels)
        for label, row in zip(labels, matrix):
            writer.writerow([label] + row.tolist())

    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=labels)
    display.plot(cmap="Blues", values_format="d")
    plt.title("Phishing Email Detection - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output / "confusion_matrix.png", dpi=160)
    plt.close()

    metrics = {
        "accuracy": round(float(accuracy), 4),
        "training_examples": len(X_train),
        "testing_examples": len(X_test),
        "classes": labels,
        "note": "Metrics are based on a small synthetic educational dataset; they do not represent real-world performance."
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=4), encoding="utf-8")
    print("\nMODEL TRAINING COMPLETED")
    print("=" * 32)
    print(f"Accuracy: {accuracy:.2%}")
    print(f"Training examples: {len(X_train)}")
    print(f"Testing examples: {len(X_test)}")
    print(f"Evaluation files saved in: {output.resolve()}")
    print("Confusion matrix: outputs/confusion_matrix.png")
    return model

def classify_email(model_path, subject, body):
    model = joblib.load(model_path)
    model_text, features = extract_features(subject, body)
    prediction = model.predict([model_text])[0]
    probabilities = model.predict_proba([model_text])[0]
    classes = model.classes_
    confidence = float(probabilities[list(classes).index(prediction)])
    print("\nEMAIL ANALYSIS")
    print("=" * 32)
    print(f"Prediction: {prediction.upper()}")
    print(f"Model confidence: {confidence:.2%}")
    print("Extracted indicators:")
    for key, value in features.items():
        print(f"  {key}: {value}")
    print("\nImportant: Treat this prediction as an aid, not proof. Verify suspicious messages independently.")

def main():
    parser = argparse.ArgumentParser(description="Train and use a basic phishing email classifier.")
    parser.add_argument("--data", default="data/emails.csv", help="CSV dataset path")
    parser.add_argument("--output", default="outputs", help="Output folder")
    parser.add_argument("--predict", action="store_true", help="Classify one email after training/loading model")
    parser.add_argument("--subject", default="", help="Email subject for prediction")
    parser.add_argument("--body", default="", help="Email body for prediction")
    args = parser.parse_args()

    model_file = Path(args.output) / "phishing_email_model.joblib"
    if args.predict:
        if not model_file.exists():
            print("Model not found. Training the model first...")
            model = train_and_evaluate(args.data, args.output)
            joblib.dump(model, model_file)
        if not args.subject and not args.body:
            parser.error("--predict requires --subject and/or --body")
        classify_email(model_file, args.subject, args.body)
    else:
        train_and_evaluate(args.data, args.output)

if __name__ == "__main__":
    main()
