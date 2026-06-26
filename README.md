# Telco Customer Churn Prediction using Random Forest

## Project Overview

This project builds a machine learning model to predict customer churn for a telecommunications company. Customer churn refers to customers who discontinue their service. Predicting churn enables businesses to identify at-risk customers and implement retention strategies.

The project demonstrates a complete machine learning workflow, including data preprocessing, feature engineering, model training, hyperparameter tuning, and model evaluation.

---

## Dataset

**Dataset:** Telco Customer Churn Dataset

The dataset contains customer demographic information, subscribed services, billing information, and whether a customer has churned.

### Target Variable

* **Churn**

  * Yes → Customer left the company
  * No → Customer stayed with the company

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn

---

## Machine Learning Workflow

### 1. Data Loading

* Load the Telco Customer Churn dataset
* Explore dataset structure
* Display feature information
* Check class distribution

---

### 2. Data Preprocessing

* Handle missing values in the `TotalCharges` column
* Convert `TotalCharges` to numeric values
* Fill missing values using the median
* Encode categorical variables using `LabelEncoder`
* Encode the target variable (`Churn`)

---

### 3. Feature Engineering

* Split the dataset into:

  * Training set (80%)
  * Testing set (20%)
* Use stratified sampling to preserve the class distribution

---

### 4. Model Training

Train an initial **Random Forest Classifier** using default parameters.

---

### 5. Hyperparameter Tuning

Optimize the Random Forest model using **RandomizedSearchCV**.

The following hyperparameters are tuned:

* Number of trees (`n_estimators`)
* Maximum tree depth (`max_depth`)
* Minimum samples required to split a node (`min_samples_split`)
* Minimum samples required at leaf nodes (`min_samples_leaf`)

---

### 6. Model Evaluation

The model is evaluated using:

* Accuracy
* Classification Report

  * Precision
  * Recall
  * F1-score
* 5-Fold Cross Validation

---

## Project Structure

```
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── churn_prediction.py
├── README.md
```

---

## Results

The project compares:

* Initial Random Forest model
* Hyperparameter-tuned Random Forest model

The tuned model generally achieves improved performance through optimized hyperparameters.

Cross-validation is also performed to evaluate the model's ability to generalize to unseen data.

---

## Skills Demonstrated

* Data Cleaning
* Missing Value Handling
* Data Preprocessing
* Feature Encoding
* Feature Scaling
* Machine Learning Classification
* Hyperparameter Optimization
* Model Evaluation
* Cross Validation
* Python Programming
* Scikit-learn

---

## Future Improvements

Potential enhancements include:

* Remove non-informative features such as `customerID`
* Compare multiple machine learning models (Logistic Regression, XGBoost, LightGBM)
* Use One-Hot Encoding for categorical variables
* Optimize using ROC-AUC or F1-score instead of accuracy
* Handle class imbalance using SMOTE or class weights
* Add Confusion Matrix and ROC Curve visualization
* Perform feature importance analysis
* Deploy the model as a web application using Streamlit or Flask

---

## How to Run

1. Clone the repository

```bash
git clone https://github.com/yourusername/telco-customer-churn.git
```

2. Install the required packages

```bash
pip install pandas numpy scikit-learn
```

3. Place the dataset in the project directory.

4. Run the script

```bash
python churn_prediction.py
```

---

## Author

**Marina Youssef Gouda**

Aspiring Machine Learning Engineer | Data Scientist | Data Analyst

GitHub Portfolio: https://github.com/MYGouda
