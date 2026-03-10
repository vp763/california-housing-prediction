# 🏠 California Housing Price Prediction

An end-to-end Machine Learning project that predicts median house prices across California districts.

Built by following **Chapter 2 of "Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow"** by Aurélien Géron.

---

## 📌 Project Overview

| Item | Details |
|---|---|
| **Goal** | Predict median house value of a California district |
| **Dataset** | California Housing Dataset (20,640 districts) |
| **Best Model** | Random Forest Regressor (tuned with Grid Search) |
| **Final RMSE** | ~$48,964 |
| **95% Confidence Interval** | $46,639 — $51,183 |

---

## 📂 Project Structure

```
california-housing/
│
├── Housing_Clean.ipynb    # Main notebook — full project with comments
├── requirements.txt       # All Python libraries needed to run this project
├── README.md              # You are reading this!
└── .gitignore             # Files and folders ignored by Git
```

---

## 🔄 Project Flow

```
Raw Data
    │
    ↓
1. Data Loading          — Download and load housing.csv
2. Data Exploration      — head(), info(), describe(), histograms
3. Train/Test Split      — 80/20 stratified split by income category
4. Data Visualization    — Plot houses on California map
5. Correlation Analysis  — Find strongest predictors
6. Feature Engineering   — Create 3 smart new columns
7. Data Preparation      — Fix missing values, encode text, scale numbers
8. Pipeline              — Automate all preparation steps
9. Model Training        — Linear Regression, Decision Tree, Random Forest
10. Hyperparameter Tuning — Grid Search across 18 combinations
11. Final Evaluation     — Test set RMSE + 95% Confidence Interval
```

---

## 🤖 Model Comparison

| Model | RMSE | Notes |
|---|---|---|
| Linear Regression | ~$67,270 | Underfits — relationship is not linear |
| Decision Tree | ~$70,172 (CV) | Overfits training data |
| Random Forest | ~$49,733 (CV) | Good balance |
| **Random Forest (tuned)** | **~$48,964** | **Best model ✅** |

---

## 🛠️ Key Techniques Used

- **Stratified Sampling** — Ensures train/test split is representative by income level
- **SimpleImputer** — Fills 207 missing `total_bedrooms` values with median
- **OneHotEncoder** — Converts `ocean_proximity` text to binary columns
- **StandardScaler** — Scales all numerical columns to mean=0, std=1
- **Custom Transformer** — `FeatureEngineering` class built with `BaseEstimator` + `TransformerMixin`
- **ColumnTransformer Pipeline** — Fully automatic end-to-end data preparation
- **Cross Validation** — 10-fold CV for honest model evaluation
- **GridSearchCV** — Automated hyperparameter tuning (90 training runs)
- **Confidence Interval** — 95% CI using scipy.stats for honest final reporting

---

## 🧪 Feature Engineering

Three new columns created from existing data — all ranked in **top 7 most important features**:

| New Feature | Formula | Importance |
|---|---|---|
| `rooms_per_house` | total_rooms / households | 0.057 |
| `bedrooms_ratio` | total_bedrooms / total_rooms | 0.068 |
| `people_per_house` | population / households | 0.106 |

---

## 📊 Top Feature Importances

| Rank | Feature | Importance |
|---|---|---|
| 1 | median_income | 0.347 |
| 2 | INLAND (category) | 0.138 |
| 3 | people_per_house | 0.106 |
| 4 | longitude | 0.078 |
| 5 | latitude | 0.070 |
| 6 | bedrooms_ratio | 0.068 |
| 7 | rooms_per_house | 0.057 |

---

## ⚙️ How to Run

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/california-housing.git
cd california-housing
```

### 2. Install required libraries
```bash
pip install -r requirements.txt
```

### 3. Open the notebook
```bash
jupyter notebook Housing_Clean.ipynb
```

### 4. Run all cells
The notebook will automatically download the dataset on first run.

---

## 📦 Requirements

See `requirements.txt` for full list. Main libraries:

- `pandas` — Data manipulation
- `numpy` — Numerical operations
- `matplotlib` — Data visualization
- `scikit-learn` — Machine learning models and pipelines
- `scipy` — Statistical calculations

---

## 📚 Reference

> Aurélien Géron — *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd Edition)
> Chapter 2: End-to-End Machine Learning Project

Dataset source: [https://github.com/ageron/data](https://github.com/ageron/data)

---

## 👨‍💻 Author

**Vishal**
- Learning ML from scratch — one project at a time 🚀
