# Student Academic Performance Prediction Using Machine Learning

## Overview
This project applies machine learning techniques to predict whether students will pass or fail a Portuguese language course. It aims to identify students who may be at risk of failing and support early intervention.

The project uses the UCI Student Performance dataset, which contains information about 649 students, including academic grades, personal backgrounds, family information, and study habits.

Five machine learning models are compared under two different scenarios to investigate how previous academic grades affect prediction performance.

## Project Objectives
- Predict students' pass/fail outcomes using machine learning.
- Compare model performance with and without previous academic grades.
- Address class imbalance to improve the identification of students at risk of failing.
- Evaluate models using multiple performance metrics.
- Interpret model predictions and identify important factors using SHAP.

## Dataset
- **Source:** [UCI Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance)
- **Number of Students:** 649
- **Target Variable:** Final Grade (G3)
- **Classification:**
  - Pass: Final grade of 10 or higher.
  - Fail: Final grade below 10.

The dataset includes academic, demographic, family, and social information.

## Methodology

### 1. Data Preprocessing
- Checked the dataset for missing values and duplicate records.
- Removed the final grade (G3) from the input features to prevent data leakage.
- Applied one-hot encoding to categorical variables.
- Standardized features for Logistic Regression and SVM.

### 2. Prediction Scenarios

Two scenarios were designed to compare prediction performance:

- **Scenario A – With Previous Grades:** Uses all 41 input features, including the first and second period grades (G1 and G2).
- **Scenario B – Without Previous Grades:** Excludes G1 and G2, using 39 features to simulate an early-warning prediction system.

### 3. Machine Learning Models
The following five classification algorithms were implemented and evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- XGBoost

Balanced class weights were applied to address the imbalance between passing and failing students.

### 4. Model Evaluation
Models were evaluated using repeated stratified 5-fold cross-validation with five repetitions (25 evaluations per model).

The evaluation metrics included:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

Special attention was given to the failing class because identifying students at risk of failure is the main objective.

### 5. Model Interpretation
SHAP (SHapley Additive Explanations) was used with XGBoost to identify the features that contributed most to the model's predictions in both scenarios.

## Results

### Scenario A – With Previous Grades
- **Best Model:** XGBoost
- **Fail F1-score:** 0.745
- **Fail Precision:** 0.711
- **Fail Recall:** 0.798
- **ROC-AUC:** 0.960

### Scenario B – Without Previous Grades
- **Best Model:** Support Vector Machine (SVM)
- **Fail F1-score:** 0.501
- **Fail Precision:** 0.462
- **Fail Recall:** 0.556
- **ROC-AUC:** 0.834

The results show that previous academic grades significantly improve prediction performance. However, the early-warning scenario demonstrates that machine learning can still identify students at risk of failure using other student-related information.

## Technologies and Tools
- **Python** – Main programming language.
- **Google Colab** – Development and experimentation environment.
- **Pandas** – Data handling and preprocessing.
- **Scikit-learn** – Machine learning models, preprocessing, and evaluation.
- **XGBoost** – Gradient boosting classification.
- **SHAP** – Model interpretation and feature importance.
- **Matplotlib** – Data visualization and result presentation.

## Limitations
- The dataset contains only 649 students from two schools in Portugal.
- Prediction performance decreases when previous academic grades are excluded.
- Further evaluation using larger and more recent datasets is needed to assess generalization to other educational institutions.

## Future Improvements
- Evaluate the models using larger and more diverse datasets.
- Perform additional hyperparameter tuning.
- Explore decision-threshold adjustments to improve the identification of students at risk of failure.

## Conclusion
This project demonstrates how machine learning can support the prediction of student academic performance. By comparing five classification models across two scenarios, it highlights the importance of previous grades while demonstrating the potential of early-warning prediction without them. SHAP analysis also provides insights into the factors influencing model predictions.
