<div align="center">

# 📰 FlipItNews — Multi-Class NLP News Classification

### Automated News Categorization Using NLTK Lemmatization, BoW & TF-IDF, and Four Supervised Classifiers

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-NLP-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![NLTK](https://img.shields.io/badge/NLTK-WordNet_Lemmatization-154F3C?style=for-the-badge)](https://www.nltk.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org)

*End-to-end NLP classification pipeline categorizing 2,225 FlipItNews articles across Business, Entertainment, Politics, Sports, and Technology verticals.*


**Live Streamlit App:** [https://pritampalit-official-flipitnews-nlp-classification-app-jydqcw.streamlit.app/](https://pritampalit-official-flipitnews-nlp-classification-app-jydqcw.streamlit.app/)
</div>

---

## 🎯 Business Context & Problem Objective

**FlipItNews** (Gurugram-based) simplifies finance, business, and capital-market news for millennials and first-time investors through AI-driven information discovery.

- **Objective:** Build an automated multi-class text classification engine to route raw news articles into five target verticals (**Business**, **Entertainment**, **Politics**, **Sports**, **Technology**) and systematically compare **Multinomial Naive Bayes**, **Random Forest**, **K-Nearest Neighbors**, and **Decision Tree** across **Bag of Words (BoW)** and **TF-IDF** representations.
- **Metric Priority:** Precision and recall are equally important (**balanced F1-score**): low precision pushes irrelevant articles into curated feeds, while low recall hides relevant stories from readers.

---

## 📊 Exploratory Data Analysis (`flipitnews-data.csv`)

- **Dimensions:** `2,225` rows $\times$ `2` columns (`Category`, `Article`), `0` nulls, `2,126` unique article texts (`99` duplicate rows, `4.45%`).
- **Raw Word Count Distribution:** Mean `390.30` words (`SD = 241.75`), median `337` words, IQR `250`–`479` words, range `90`–`4,492` words.

| Category | Articles | Share (%) | Label ID |
| :--- | ---: | ---: | :---: |
| **Sports** | 511 | 22.97% | `3` |
| **Business** | 510 | 22.92% | `0` |
| **Politics** | 417 | 18.74% | `2` |
| **Technology** | 401 | 18.02% | `4` |
| **Entertainment** | 386 | 17.35% | `1` |
| **Total** | **2,225** | **100.00%** | — |

<div align="center">
  <img src="outputs/eda_distribution.png" alt="Category and Word Count Distribution" width="820" />
</div>

---

## ⚙️ NLP Pipeline & Zero-Leakage Design

1. **Text Preprocessing (`preprocess_text`):**
   - Regex cleanup (`re.sub(r"[^a-zA-Z]", " ", text)`), lowercasing, and `nltk.word_tokenize`.
   - English stopword removal (`nltk.corpus.stopwords`) + single-character token filtering.
   - Dictionary-based normalization via `WordNetLemmatizer`.
2. **Stratified `75:25` Split:** `1,668` training articles and `557` test articles (`random_state=42`, `stratify=y`).
3. **Train-Only Vectorization (`vectorize_text`):** Both `CountVectorizer` (Bag of Words) and `TfidfVectorizer` (TF-IDF) are fit strictly on `X_train` and applied to `X_test`, preventing test vocabulary/IDF leakage (`21,882` training vocabulary features).

---

## 📈 Measured Model Benchmark (`flipitnews_nlp.py`, 557 Test Articles)

| Rank | Classifier Model | BoW Accuracy | BoW Weighted F1 | TF-IDF Accuracy | TF-IDF Weighted F1 |
| :---: | :--- | ---: | ---: | ---: | ---: |
| **1** | **Multinomial Naive Bayes** | **98.03%** | **0.9802** | **97.13%** | **0.9713** |
| **2** | **Random Forest (`100` trees)** | 96.41% | 0.9640 | **96.77%** | **0.9677** |
| **3** | **Nearest Neighbors (`k=5`)** | 66.43% | 0.6727 | **94.25%** | **0.9429** |
| **4** | **Decision Tree** | 85.28% | 0.8523 | 84.92% | 0.8498 |

### Key Analytical Takeaways
- **Why Multinomial Naive Bayes Leads (`98.03%` BoW / `97.13%` TF-IDF):** Generative word-likelihood aggregation scales cleanly across `21,882` sparse lexical features without overfitting single keywords, achieving `1.00` F1 on **Sports** (`128/128`) and millisecond inference latency.
- **Why Random Forest Outperforms a Single Decision Tree (`+11.85` pts TF-IDF):** Bagging `100` decorrelated trees stabilizes high-variance greedy splits (`84.92%` $\to$ `96.77%`).
- **Why KNN Jumps `+27.82` Points from BoW (`66.43%`) to TF-IDF (`94.25%`):** Raw BoW vector norms grow with article length and distort Euclidean distance; TF-IDF's L2 normalization projects documents onto a unit hypersphere, aligning Euclidean distance with cosine similarity.
- **Error Patterns:** Most cross-class confusion occurs among **Business**, **Politics**, and **Technology** (e.g., Decision Tree misclassifying `17` Business articles as Politics under TF-IDF) due to shared regulatory and corporate-policy vocabulary.

<div align="center">
  <img src="outputs/confusion_matrices_tfidf.png" alt="TF-IDF Confusion Matrices" width="820" />
</div>

---

## 📁 Repository Structure

```text
FlipItNews-NLP-Classification/
├── flipitnews_nlp.py                  # Modular CLI pipeline (NLTK + BoW/TF-IDF + 4 classifiers)
├── FlipItNews_NLP_Classification.ipynb# Full exploratory notebook with visualizations
├── flipitnews-data.csv                # 2,225 labeled news articles
├── outputs/
│   ├── eda_distribution.png           # Class counts & word-count boxplots
│   ├── confusion_matrices_tfidf.png   # 2x2 confusion matrix grid (TF-IDF)
│   └── confusion_matrices_bow.png     # 2x2 confusion matrix grid (Bag of Words)
├── tests/
│   └── test_flipitnews.py             # Unit tests for preprocessing, vectorization & evaluation
├── requirements.txt
├── pytest.ini
└── .gitignore
```

---

## 🚀 How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run unit tests
python -m pytest -q

# 3. Execute full BoW vs. TF-IDF benchmark and regenerate charts
python flipitnews_nlp.py --vectorizer both
```
