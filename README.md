# Credit Card Fraud Detection using NumPy

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![NumPy](https://img.shields.io/badge/Library-NumPy-orange)
![Status](https://img.shields.io/badge/Status-Completed-green)

A Data Science project implementing end-to-end Machine Learning pipelines for Credit Card Fraud Detection **without using high-level ML libraries** (like Scikit-learn) for core algorithms. This project demonstrates a deep understanding of mathematical concepts, vectorization, and algorithm implementation using pure **NumPy**.

---

## Table of Contents
- [Introduction](#introduction)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Results](#results)
- [Challenges & Solutions](#challenges--solutions)
- [Future Improvements](#future-improvements)

---

## Introduction

Credit card fraud is a significant problem in the financial sector. The challenge lies in detecting a very small number of fraudulent transactions among a vast ocean of legitimate ones.

**Key Constraints of this Project:**
To ensure a deep understanding of the underlying mathematics, this project restricts the use of libraries:
- **Allowed:** `NumPy` (for all data manipulation, linear algebra, and model implementation), `Matplotlib/Seaborn` (for visualization only).
- **Prohibited:** `Pandas`, `Scikit-learn` (for data splitting, scaling, modeling, or metrics).

## Dataset

- **Source:** [Kaggle Credit Card Fraud Detection Dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud)
- **Size:** 284,807 transactions.
- **Imbalance:** Only 492 fraud cases (**0.172%**).
- **Features:**
    - `Time`: Seconds elapsed between each transaction and the first transaction.
    - `Amount`: Transaction amount.
    - `V1` to `V28`: Principal components obtained with PCA (anonymized).
    - `Class`: Target variable (1 = Fraud, 0 = Normal).

---

## Project Structure

```text
credit-card-fraud-numpy/
├── data/
│   ├── raw/                 # Original CSV file (creditcard.csv)
│   └── processed/           # Processed .pkl files
├── notebooks/
│   ├── 01_data_exploration.ipynb   # EDA, Statistics, Hypothesis Testing
│   ├── 02_preprocessing.ipynb      # Cleaning, Scaling, SMOTE, Split
│   └── 03_modeling.ipynb           # Model Training (Logistic Regression) & Eval
├── src/
│   ├── __init__.py
│   ├── data_processing.py   # ETL, Scaling, SMOTE implementation
│   ├── visualization.py     # Plotting functions
│   └── models.py            # Logistic Regression & Metrics from scratch
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation

```

---

## Methodology

### 1. Data Preprocessing (NumPy Only)
- **Loading:** Custom CSV parser using `np.genfromtxt`.
- **Scaling:**
    - `Amount`: Log transformation (`log1p`) followed by Z-score Standardization.
    - `Time`: Z-score Standardization.
- **Splitting:** Custom **Stratified Train-Test Split** to preserve the class ratio (80/20 split).

### 2. Handling Class Imbalance
Since the dataset is highly imbalanced, three strategies were implemented from scratch:
1.  **Class Weighting:** Modifying the Loss function to penalize fraud misclassification heavily.
2.  **Ensemble Under-sampling:** Creating N balanced "bags" (all fraud + random normal subset) and training an ensemble of models.
3.  **SMOTE (Synthetic Minority Over-sampling Technique):**
    - Calculated **Euclidean Distance Matrix** via vectorization.
    - Implemented **k-Nearest Neighbors** search.
    - Generated synthetic points via linear interpolation

### 3. Feature Engineering
- **Polynomial Features:** Squared terms for top correlated features
- **Interaction Features:** Pairwise products of top features.
- **Statistical Aggregates:** Mean, Median, Max across V1-V28.
- **Non-linear mapping:** Binning `V11` based on risk analysis.

### 4. Model Implementation (Logistic Regression)
Implemented a class-based `LogisticRegression` with:
- **Sigmoid Activation**
- **Loss Function:** Binary Cross-Entropy with L2 Regularization.
- **Optimizer:** Gradient Descent.
- **Early Stopping:** To prevent overfitting.

---

## Installation & Setup

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/RamanujanJR/credit-card-fraud-numpy.git
    cd credit-card-fraud-numpy
    ```

2.  **Create a virtual environment (optional but recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Download Data:**
    Download `creditcard.csv` from Kaggle and place it in `data/raw/`.

---

## Usage

Run the notebooks in order:

1.  **Exploratory Data Analysis:**
    ```bash
    jupyter notebook notebooks/01_data_exploration.ipynb
    ```
2.  **Preprocessing & Feature Engineering:**
    ```bash
    jupyter notebook notebooks/02_preprocessing.ipynb
    ```
3.  **Model Training & Evaluation:**
    ```bash
    jupyter notebook notebooks/03_modeling.ipynb
    ```

---

## Challenges & Solutions

1.  **Vectorization (No Loops):**
    *   *Challenge:* Calculating distance matrix for SMOTE using loops is too slow.
    *   *Solution:* Used the algebraic expansion to compute distances using matrix multiplication.

2.  **Numerical Stability:**
    *   *Challenge:* `np.exp(-z)` overflows for large negative z.
    *   *Solution:* Implemented a stable Sigmoid function that handles positive and negative inputs separately.

3.  **Memory Management:**
    *   *Challenge:* Large distance matrices consume RAM.
    *   *Solution:* Optimized data types (using `float32` instead of `float64`) and processed data in batches where necessary.

---

## Future Improvements

- Implement **Neural Networks** from scratch (using NumPy) to capture complex non-linear relationships.
- Implement **Decision Trees** or **Random Forest** using NumPy for better interpretability.
- Develop a real-time inference API.