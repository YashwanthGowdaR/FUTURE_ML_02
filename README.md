# Support Ticket Classification & Prioritization

**Machine Learning Task 2 — Future Interns (2026)**

An end-to-end NLP system that automatically **classifies IT support tickets into categories** and **assigns priority levels** using Machine Learning.

---

## Problem Statement

Customer support teams receive thousands of tickets daily. Without automation:
- Tickets are not categorized properly
- Urgent issues get delayed
- Support teams waste time sorting instead of solving

This project solves that with a decision-support ML system.

---

## Dataset

- **Source:** IT Service Ticket Classification Dataset (47,837 real helpdesk tickets)
- **Text column:** `Document` — pre-cleaned ticket descriptions
- **Label column:** `Topic_group` — 8 IT categories
- **Priority:** Rule-based assignment using urgency keyword patterns

---

## Categories

| Category | Description |
|---|---|
| Hardware | Device/equipment issues |
| HR Support | HR requests, leave, timecards |
| Access | Login, passwords, permissions |
| Miscellaneous | General/unclassified |
| Storage | Folder, mailbox, file system |
| Purchase | Procurement requests |
| Internal Project | Project-related tickets |
| Administrative rights | Admin/software install requests |

---

## Pipeline

```
Raw Ticket Text
      ↓
Text Preprocessing (lowercase, stopword removal, lemmatization)
      ↓
TF-IDF Feature Extraction (unigrams + bigrams, 5000 features)
      ↓
┌──────────────────┐      ┌──────────────────┐
│ Category Model   │      │ Priority Model   │
│ Logistic Reg.    │      │ Linear SVM       │
│ Accuracy: 84.9%  │      │ Accuracy: 95.8%  │
└──────────────────┘      └──────────────────┘
      ↓                          ↓
  Category                   Priority
(Hardware, Access…)       (High/Medium/Low)
```

---

## Models Chosen

### Category Classifier — Logistic Regression (84.9% accuracy)
Chosen as the best model for classifying tickets into 8 categories.
Logistic Regression handles multi-class problems well and produces interpretable results via TF-IDF feature weights.

| Model | Category Accuracy |
|---|---|
| **Logistic Regression ✅ (chosen)** | **84.9%** |
| Linear SVM | 84.8% |
| Random Forest | 84.0% |
| Naive Bayes | 77.2% |

### Priority Classifier — Linear SVM (95.8% accuracy)
Chosen as the best model for assigning priority levels (High / Medium / Low).
Linear SVM excels at finding sharp decision boundaries — ideal for priority where urgency keywords create clear separations.

| Model | Priority Accuracy |
|---|---|
| Logistic Regression | 93.9% |
| Random Forest | 94.0% |
| **Linear SVM ✅ (chosen)** | **95.8%** |
| Naive Bayes | 78.6% |

### Feature Extraction — TF-IDF Vectorizer
Converts raw cleaned text into 5,000 numerical features using unigrams + bigrams.
Both classifiers above use this as their input representation.

---

## Full Results Comparison

| Model | Category Accuracy | Priority Accuracy |
|---|---|---|
| Logistic Regression | **84.9%** | 93.9% |
| Random Forest | 84.0% | 94.0% |
| **Linear SVM** | 84.8% | **95.8%** |
| Naive Bayes | 77.2% | 78.6% |

---

## Key Features

- Text cleaning: lowercasing, punctuation removal, stopword removal, lemmatization
- Feature extraction: TF-IDF with unigrams & bigrams
- Two independent classifiers: one for category, one for priority
- Model evaluation: accuracy, precision, recall, F1-score, confusion matrix
- Feature importance: top predictive TF-IDF words per category
- Saved models: reload and classify without retraining

---

## Tech Stack

- Python 3.10
- pandas, numpy
- NLTK (stopwords, lemmatization)
- scikit-learn (TF-IDF, Logistic Regression, LinearSVC, Random Forest, Naive Bayes)
- matplotlib, seaborn, wordcloud
- joblib (model persistence)
- Jupyter Notebook

---

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/FUTURE_ML_02.git
cd FUTURE_ML_02

# 2. Create virtual environment
python -m venv .venv
.venv\Scripts\activate       # Windows
source .venv/bin/activate    # macOS/Linux

# 3. Install dependencies
pip install pandas numpy scikit-learn nltk matplotlib seaborn wordcloud joblib jupyter

# 4. Add dataset to dataset/ folder
# Place all_tickets_processed_improved_v3.csv in the dataset/ directory

# 5. Launch notebook
jupyter notebook support_ticket_classification.ipynb
```

---

## Project Structure

```
FUTURE_ML_02/
├── support_ticket_classification.ipynb   # Main notebook
├── models/
│   ├── model_category.pkl                # Trained category classifier
│   ├── model_priority.pkl                # Trained priority classifier
│   ├── tfidf_vectorizer.pkl              # Fitted TF-IDF vectorizer
│   ├── label_encoder_category.pkl
│   └── label_encoder_priority.pkl
├── dataset/                              # (not pushed to GitHub)
│   └── all_tickets_processed_improved_v3.csv
├── eda_distributions.png
├── wordclouds.png
├── confusion_matrix_category.png
├── confusion_matrix_priority.png
├── model_comparison.png
├── feature_importance.png
├── .gitignore
└── README.md
```

---

## Internship

Built as part of the **Future Interns ML Internship 2026 — Task 2**.
