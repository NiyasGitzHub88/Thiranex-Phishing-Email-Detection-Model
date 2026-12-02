# Thiranex - Phishing Email Detection Model

## Project overview
A beginner-friendly machine-learning project that classifies email text as **Phishing** or **Safe**. It uses scikit-learn's TF-IDF text features and Logistic Regression. Before model training, it extracts simple indicators such as URL count, urgent wording, credential-related words, reward-related words, and suspicious URL patterns.

## Features
- Trains on a labelled CSV dataset containing phishing and legitimate (safe) email examples.
- Extracts URL and keyword indicators from subject and body.
- Classifies messages as `phishing` or `safe`.
- Reports accuracy, precision, recall, F1-score, and a confusion matrix.
- Saves a trained model for later prediction.
- Includes a sample dataset made of synthetic examples for learning.

## Project structure
```text
Thiranex_Phishing_Email_Detection/
├── phishing_email_detector.py
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── emails.csv
└── outputs/
    └── (generated after running)
```

## Requirements
- Python 3.9 or later
- Packages listed in `requirements.txt`

## Installation
```bash
py -m pip install -r requirements.txt
```

## Train and evaluate
Run from the project folder:
```bash
py phishing_email_detector.py
```
The model and evaluation files are saved in `outputs/`.

## Classify an email
```bash
py phishing_email_detector.py --predict --subject "Verify your account now" --body "Your account will be suspended. Sign in at http://example.invalid"
```
The program prints the predicted class, model confidence, and extracted indicators.

## Understanding the evaluation
- Accuracy: fraction of test emails classified correctly.
- Precision: how many emails predicted as phishing were phishing in the test set.
- Recall: how many phishing emails in the test set were detected.
- F1-score: balance between precision and recall.
- Confusion matrix: counts correct and incorrect predictions for each class.

## Dataset and limitations
The included dataset is **small and synthetic**, created for demonstration and learning. It is not a representative real-world email corpus. High accuracy on this dataset does not mean the model is reliable against real phishing campaigns. Real deployment requires a larger, diverse, carefully labelled dataset, validation on unseen real-world messages, ongoing updates, and human review. The model may produce false positives and false negatives. Do not click links or open attachments to test an email.

## Ethical use
Use this project for education and defensive awareness. Do not use its predictions as the sole basis for security decisions.
