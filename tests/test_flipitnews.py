import numpy as np
import pytest

from flipitnews_nlp import build_models, ensure_nltk_resources, evaluate_model, preprocess_text, vectorize_text


@pytest.fixture(scope="module")
def nltk_ready():
    ensure_nltk_resources()


def test_preprocess_text_cleans_lowercases_stopwords_and_lemmatizes(nltk_ready):
    raw = "Markets surged 25% in Q3! Companies & investors watched stocks closely."
    cleaned = preprocess_text(raw)
    assert "25" not in cleaned
    assert "%" not in cleaned
    assert "!" not in cleaned
    assert "in" not in cleaned.split()
    assert "market" in cleaned.split()
    assert "company" in cleaned.split()
    assert "investor" in cleaned.split()


def test_vectorize_text_bow_and_tfidf_fit_on_train_only():
    train = ["stock market profit revenue", "football match goal stadium"]
    test = ["market revenue unseenword"]

    x_tr_bow, x_te_bow, vec_bow, label_bow = vectorize_text(train, test, method="bow")
    assert label_bow == "Bag of Words"
    assert x_tr_bow.shape[1] == x_te_bow.shape[1]
    assert "unseenword" not in vec_bow.vocabulary_

    x_tr_tfidf, x_te_tfidf, vec_tfidf, label_tfidf = vectorize_text(train, test, method="tfidf")
    assert label_tfidf == "TF-IDF"
    assert x_tr_tfidf.shape[1] == x_te_tfidf.shape[1]
    assert "unseenword" not in vec_tfidf.vocabulary_


def test_vectorize_text_invalid_method_raises():
    with pytest.raises(ValueError, match="Unsupported vectorization method"):
        vectorize_text(["a b"], ["a b"], method="word2vec")


def test_build_models_returns_all_four_classifiers():
    models = build_models()
    assert set(models.keys()) == {"Naive Bayes", "Decision Tree", "Nearest Neighbors", "Random Forest"}


def test_evaluate_model_computes_metrics_and_confusion_matrix():
    train = [
        "stock market profit bank", "corporate revenue share",
        "football goal team coach", "tennis match tournament",
        "stock market bank", "football match coach",
    ]
    test = ["stock share profit", "football stadium goal"]
    y_train = np.array([0, 0, 1, 1, 0, 1])
    y_test = np.array([0, 1])
    x_tr, x_te, _, _ = vectorize_text(train, test, method="tfidf")

    nb = build_models()["Naive Bayes"]
    metrics, cm, report = evaluate_model(nb, x_tr, x_te, y_train, y_test, ["Business", "Sports"], "Naive Bayes")
    assert metrics["Accuracy"] == 1.0
    assert cm.shape == (2, 2)
    assert "Business" in report and "Sports" in report
