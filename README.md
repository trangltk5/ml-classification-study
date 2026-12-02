# 🤖 Machine Learning Classification Study (Decision Tree vs k-NN)

A Python Machine Learning experiment comparing two classic supervised classification algorithms—**Decision Tree (ID3 with Entropy)** and **K-Nearest Neighbors (k-NN)**—on the **Iris** and **Wine** datasets using `scikit-learn` and `pandas`.

---

## ✨ Highlights

- **Stratified Train/Test Split:** 80/20 split (`random_state=42`, `stratify=y`) for reproducible and balanced class evaluation.
- **Models Compared:**
  - **Decision Tree (ID3):** `DecisionTreeClassifier(criterion="entropy", random_state=42)`
  - **K-Nearest Neighbors (k-NN):** `KNeighborsClassifier(n_neighbors=3)`
- **Evaluation Metrics:** Accuracy, Confusion Matrix, Precision, Recall, and F1-score (`classification_report`).

---

## 📊 Experimental Results

| Dataset | Test Samples | Decision Tree (ID3) Accuracy | k-NN (`k=3`) Accuracy |
| :--- | :---: | :---: | :---: |
| **Iris** | 30 | `0.9333` (93.33%) | `1.0000` (100.00%) |
| **Wine** | 36 | `0.9722` (97.22%) | `0.7500` (75.00%) |

> **Key Observation:** On the **Wine** dataset, Decision Tree (`97.22%`) significantly outperforms unscaled k-NN (`75.00%`) because tree-based splits are invariant to feature scales, whereas distance-based k-NN is sensitive to unnormalized feature magnitudes.

---

## 🛠 Tech Stack

- **Language:** Python 3.13
- **Libraries:** `pandas`, `scikit-learn`

---

## 📂 Project Structure

```text
ml-classification-study/
├── bth2.py             # Training & evaluation pipeline for Iris and Wine datasets
├── requirements.txt    # Python dependencies
├── .gitignore
└── README.md
```

---

## 🚀 How to Run

```bash
pip install -r requirements.txt
python bth2.py
```
