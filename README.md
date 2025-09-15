# please check assignment-4-agryahalder98

# DA5401 Assignment #4

**Name:** Agrya Halder
**Roll:** ED25D900

# Fraud Detection with GMM-Based Synthetic Sampling for Imbalanced Data

---

## 📌 Problem Statement

The task is to build a **fraud detection model** on a **highly imbalanced dataset** (Kaggle Credit Card Fraud dataset), where fraudulent transactions form only a tiny fraction of the data.
The main challenge is to train a classifier that can effectively detect the minority (fraud) class without overfitting or producing too many false positives.

To address this, we explore **Gaussian Mixture Model (GMM)-based synthetic sampling**, compare it with a baseline, and evaluate its effectiveness in handling class imbalance.

---

## ⚙️ Tasks & Methods

### 🔹 Part A: Baseline Model and Data Analysis

1. **Data Loading & Analysis**

   * Load `creditcard.csv`.
   * Print class distribution and comment on imbalance.

2. **Baseline Model**

   * Train **Logistic Regression** on the original imbalanced dataset.
   * Keep test set unmodified to reflect real-world imbalance.

3. **Baseline Evaluation**

   * Use **Precision, Recall, and F1-score** (not just Accuracy) to evaluate fraud detection.

---

### 🔹 Part B: Gaussian Mixture Model (GMM) for Synthetic Sampling

1. **Theoretical Foundation**

   * Difference between **SMOTE** and **GMM-based sampling**.
   * Why GMM captures complex distributions (multiple sub-groups in fraud class).

2. **GMM Implementation**

   * Fit GMM to **minority class only**.
   * Select optimal number of components using **AIC/BIC**.

3. **Synthetic Data Generation**

   * Sample new fraud points from fitted GMM.
   * Combine synthetic with original minority data to balance the training set.

4. **Rebalancing with CBU + GMM**

   * Apply **Clustering-Based Undersampling (CBU)** to reduce majority class size.
   * Combine with GMM-synthetic minority data to form a balanced dataset.

---

### 🔹 Part C: Performance Evaluation and Conclusion

1. **Model Training & Evaluation**

   * Train Logistic Regression on:

     * GMM-only balanced dataset
     * CBU + GMM balanced dataset
   * Evaluate on original test set.

2. **Comparative Analysis**

   * Compare **Precision, Recall, F1-score** (focus on fraud class).
   * Use **summary tables and bar plots**.
   * Analyze improvements in detecting the minority class.

3. **Final Recommendation**

   * Assess whether GMM-based oversampling improved detection.
   * Provide justification with empirical results + theoretical reasoning.

---

## 📊 Evaluation Metrics Used

* Accuracy
* Precision, Recall, F1-score
* Per-class accuracies (Normal vs Fraud)
* AUC-ROC
* Confusion Matrices
* Visualization: bar charts, ROC and PR curves

---

## 🚀 How to Run

1. Open the Jupyter Notebook:

   ```bash
   jupyter notebook "DA5401 A4_ED25D900.ipynb"
   ```

2. Run all cells to reproduce:

   * Data preprocessing
   * Baseline model training
   * GMM fitting & synthetic sampling
   * Model evaluations

---

## 📂 File Structure

```
├── DA5401 A4_ED25D900.ipynb   # Jupyter Notebook with implementation
├── DA5401 A4 GMM.pdf          # Assignment guidelines
├── README.md                  # Project documentation
└── creditcard.csv             # Dataset (to be added manually)
```
