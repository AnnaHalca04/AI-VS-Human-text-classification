# AI vs Human Text Classification

A binary text classification project that distinguishes between AI-generated and human-written text, comparing two machine learning approaches: Multinomial Naive Bayes and Support Vector Machine (SVM).

---

## Dataset

- **Source:** Kaggle — "AI vs Human Text" dataset (modified)
- **Size:** 2,000 samples (1,000 AI-generated, 1,000 human-written)
- **Split:** 80% training / 20% test, stratified

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3 |
| ML Models | Multinomial Naive Bayes, SVM |
| Vectorization | TF-IDF (max 5,000 features) |
| Libraries | scikit-learn, pandas, seaborn, matplotlib |
| Environment | Google Colab |

---

## Approach

Both models use TF-IDF vectorization with a maximum of 5,000 features. Text is lowercased before vectorization. The dataset is balanced (50/50 split between classes), which simplifies evaluation.

```
Raw Text → Lowercase → TF-IDF Vectorization → Model → Prediction
```

---

## Results

### Naive Bayes

| Metric | AI | Human | Macro Avg |
|---|---|---|---|
| Precision | 0.97 | 0.89 | 0.93 |
| Recall | 0.89 | 0.97 | 0.93 |
| F1-Score | 0.92 | 0.93 | 0.93 |

**Accuracy: 92.75%**

### SVM

SVM outperformed Naive Bayes across all metrics, showing more balanced precision and recall between classes.

---

## Key Observations

- Naive Bayes shows higher precision for AI-generated text (0.97) but lower recall — it correctly identifies AI text when it predicts it, but misses some cases
- Human text shows the opposite pattern: lower precision, higher recall
- SVM produces a more balanced classification overall
- Both models perform well given the relatively simple preprocessing pipeline

---

## Project Structure

```
├── naive_bayes_classifier.py   # Naive Bayes model + evaluation
├── svm_classifier.py           # SVM model + evaluation 
└── README.md
```

---

## How to Run

```bash
pip install scikit-learn pandas seaborn matplotlib
python naive_bayes_classifier.py
```

Make sure the dataset CSV is available at the path specified in the script.

---

## Project Status

Academic project — developed as part of the Machine Learning course at Politehnica University of Bucharest (2025–2026). Team project (2 members).
