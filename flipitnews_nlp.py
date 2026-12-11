"""FlipItNews NLP multi-class news article classification pipeline.

Provides text preprocessing, target encoding, configurable vectorization
(Bag of Words or TF-IDF), and training/evaluation across Naive Bayes,
Decision Tree, Nearest Neighbors, and Random Forest classifiers.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier


def ensure_nltk_resources() -> None:
    """Download required NLTK corpora/tokenizers if not already present."""
    resources = {
        "corpora/stopwords": "stopwords",
        "tokenizers/punkt": "punkt",
        "tokenizers/punkt_tab": "punkt_tab",
        "corpora/wordnet": "wordnet",
        "corpora/omw-1.4": "omw-1.4",
    }
    for lookup_path, package_name in resources.items():
        try:
            nltk.data.find(lookup_path)
        except LookupError:
            nltk.download(package_name, quiet=True)


def preprocess_text(
    text: str,
    stop_words: set[str] | None = None,
    lemmatizer: WordNetLemmatizer | None = None,
) -> str:
    """Clean, tokenize, remove stopwords, and lemmatize a news article."""
    if stop_words is None:
        stop_words = set(stopwords.words("english"))
    if lemmatizer is None:
        lemmatizer = WordNetLemmatizer()

    letters_only = re.sub(r"[^a-zA-Z]", " ", str(text)).lower()
    tokens = word_tokenize(letters_only)
    cleaned_tokens = [
        lemmatizer.lemmatize(tok)
        for tok in tokens
        if tok not in stop_words and len(tok) > 1
    ]
    return " ".join(cleaned_tokens)


def vectorize_text(
    X_train: Iterable[str],
    X_test: Iterable[str],
    method: str = "tfidf",
):
    """Fit a Bag of Words or TF-IDF vectorizer on train text and transform both splits."""
    normalized = method.strip().lower()
    if normalized in {"bow", "bag_of_words", "count"}:
        vectorizer = CountVectorizer()
        label = "Bag of Words"
    elif normalized in {"tfidf", "tf-idf"}:
        vectorizer = TfidfVectorizer()
        label = "TF-IDF"
    else:
        raise ValueError(f"Unsupported vectorization method: {method!r}. Use 'bow' or 'tfidf'.")

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    return X_train_vec, X_test_vec, vectorizer, label


def build_models() -> Dict[str, object]:
    """Return the four classifiers evaluated for FlipItNews categorization."""
    return {
        "Naive Bayes": MultinomialNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }


def evaluate_model(
    model: object,
    X_train_vec,
    X_test_vec,
    y_train: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    model_name: str,
) -> Tuple[Dict[str, float | str], np.ndarray, str]:
    """Fit a classifier and compute metrics, confusion matrix, and classification report."""
    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)

    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision (Weighted)": precision_score(y_test, y_pred, average="weighted"),
        "Recall (Weighted)": recall_score(y_test, y_pred, average="weighted"),
        "F1-Score (Weighted)": f1_score(y_test, y_pred, average="weighted"),
    }
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=class_names)
    return metrics, cm, report


def save_confusion_matrix_grid(
    cms: Dict[str, np.ndarray],
    class_names: List[str],
    title: str,
    output_path: Path,
) -> None:
    """Save a 2x2 grid of confusion matrix heatmaps for the evaluated models."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    for ax, (name, cm) in zip(axes.flat, cms.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
        )
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Category")
        ax.set_ylabel("Actual Category")
    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_pipeline(
    data_path: Path,
    vectorizer_choice: str = "tfidf",
    output_dir: Path | None = None,
) -> pd.DataFrame:
    """Execute the full FlipItNews NLP pipeline and return a comparison DataFrame."""
    ensure_nltk_resources()
    df = pd.read_csv(data_path)
    print(f"Dataset shape: {df.shape}")
    print("\nCategory distribution:")
    print(df["Category"].value_counts())

    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()
    df["Cleaned_Article"] = df["Article"].apply(
        lambda text: preprocess_text(text, stop_words=stop_words, lemmatizer=lemmatizer)
    )

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["Category"])
    class_names = list(label_encoder.classes_)
    print("\nLabel encoding mapping:", {cls: int(idx) for idx, cls in enumerate(class_names)})

    X_train, X_test, y_train, y_test = train_test_split(
        df["Cleaned_Article"], y, test_size=0.25, random_state=42, stratify=y
    )
    print(f"75:25 Split shapes -> X_train: {X_train.shape}, X_test: {X_test.shape}")

    methods = ["bow", "tfidf"] if vectorizer_choice == "both" else [vectorizer_choice]
    all_rows: List[Dict[str, float | str]] = []

    for method in methods:
        X_train_vec, X_test_vec, _, method_label = vectorize_text(X_train, X_test, method=method)
        print(
            f"\n[{method_label}] Vectorized shapes -> "
            f"Train: {X_train_vec.shape}, Test: {X_test_vec.shape}"
        )

        cms: Dict[str, np.ndarray] = {}
        for model_name, model in build_models().items():
            metrics, cm, report = evaluate_model(
                model, X_train_vec, X_test_vec, y_train, y_test, class_names, model_name
            )
            metrics["Vectorizer"] = method_label
            all_rows.append(metrics)
            cms[model_name] = cm
            print(f"\n--- {model_name} ({method_label}) ---")
            print(f"Accuracy: {metrics['Accuracy']:.4f}")
            print(report)

        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            slug = method.lower().replace("-", "")
            save_confusion_matrix_grid(
                cms,
                class_names,
                title=f"FlipItNews Confusion Matrices ({method_label})",
                output_path=output_dir / f"confusion_matrices_{slug}.png",
            )

    summary_df = pd.DataFrame(all_rows)[
        [
            "Vectorizer",
            "Model",
            "Accuracy",
            "Precision (Weighted)",
            "Recall (Weighted)",
            "F1-Score (Weighted)",
        ]
    ]
    print("\n=== Model Comparison Summary ===")
    print(summary_df.to_string(index=False))
    return summary_df


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the FlipItNews NLP pipeline."""
    parser = argparse.ArgumentParser(description="FlipItNews NLP Classification Pipeline")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parent / "flipitnews-data.csv",
        help="Path to flipitnews-data.csv",
    )
    parser.add_argument(
        "--vectorizer",
        choices=["bow", "tfidf", "both"],
        default="both",
        help="Text vectorization strategy (or 'both' to compare).",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Prompt interactively to choose between Bag of Words and TF-IDF.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
        help="Directory to save confusion matrix plots.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    choice = args.vectorizer
    if args.interactive:
        user_input = input("Choose vectorization method ('bow' or 'tfidf'): ").strip().lower()
        choice = user_input or "tfidf"
    run_pipeline(data_path=args.data, vectorizer_choice=choice, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
