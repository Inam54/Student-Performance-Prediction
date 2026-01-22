# 🎓 Student Performance Prediction System

## 📄 Project Overview
Predict a student's overall academic performance (average score) based on demographic, educational, and test-related features.  
This project demonstrates a complete machine learning workflow: data preprocessing, feature engineering, model training, feature importance analysis, and evaluation using Python and scikit-learn.

## 🗂 Dataset
**Source:** Kaggle – Student Performance Dataset  
[Student Performance Dataset Link](https://www.kaggle.com/datasets/kryusufkaya/student-performance)

**Description:**  
The dataset contains demographic and educational attributes including gender, race/ethnicity, parental level of education, lunch type, test preparation course, and scores in math, reading, and writing.  
**Target Variable:** `average` (computed from math, reading, and writing scores)

## 🧰 Project Files
- `student_performance_prediction.py` – Python script implementing Decision Tree and Random Forest Regressor models.
- `Dataset/StudentsPerformance.csv` – Raw dataset (excluded from GitHub via `.gitignore`).
- `requirements.txt` – Python dependencies for the project.

## 🔧 Key Techniques Used
**Data Preprocessing:**
- Label Encoding for ordinal categorical features (`parental level of education`)
- One-hot Encoding for nominal categorical features (`gender`, `race/ethnicity`, `lunch`, `test preparation course`)
- Feature Scaling using `StandardScaler` for numerical features (`math score`, `reading score`, `writing score`)

**Modeling:**
- Decision Tree Regressor
- Random Forest Regressor
- Train-test split (80/20)

**Feature Analysis:**
- Feature importance extraction for both Decision Tree and Random Forest models

**Evaluation Metrics:**
- R² Score
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)

## 📊 Model Evaluation
| Model                     | R² Score | MAE    | MSE     | RMSE   |
|----------------------------|-----------|--------|---------|--------|
| Decision Tree Regressor    | 0.988       |  0.074   | 0.011     | 0.106    |
| Random Forest Regressor    | 0.993       | 0.035    | 0.006     | 0.079    |

## 💡 Learning Outcomes
- Built end-to-end ML pipeline for regression problems
- Applied proper encoding and scaling for categorical and numerical features
- Performed feature importance analysis
- Compared single-tree and ensemble regression models
- Understood model evaluation metrics and trade-offs

## 🚀 Future Improvements
- Hyperparameter tuning for Decision Tree and Random Forest
- Implement cross-validation for more robust model evaluation
- Try ensemble methods like Gradient Boosting or XGBoost
- Explore deployment via Flask or FastAPI
- Visualization of feature importance using SHAP or Matplotlib

## 🛠 Tech Stack
- Python
- pandas, NumPy
- scikit-learn

## 📁 Project Structure
Student-Performance-Prediction/
├── Dataset/
│ └── StudentsPerformance.csv
├── student_performance_prediction.py
├── requirements.txt
└── README.md


## 👤 Author
**Inam Ur Rehman**  
BS Computer Engineering (ITU)  
Focus: Machine Learning | Deep Learning | AI Engineering