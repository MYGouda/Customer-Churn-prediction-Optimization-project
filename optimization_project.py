import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV,cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

#Load and exploring Dataset
df= pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
print(df.info())
print(df['Churn'].value_counts())
print(df.head())

#Handling for missing values

df['TotalCharges']=pd.to_numeric(df['TotalCharges'], errors='coerce')
print(df.isnull().sum())

df['TotalCharges']=df['TotalCharges'].fillna(df['TotalCharges'].median())
print(df.isnull().sum())

#Encode Categorical Data
label_encoder=LabelEncoder()
for col in df.select_dtypes(include=['object']).columns:
    if col != 'Churn':
        df[col]=label_encoder.fit_transform(df[col])

#Encode target 
df['Churn']=label_encoder.fit_transform(df['Churn'])


#Encode numerical data
scaler=StandardScaler()
features=['tenure','MonthlyCharges','TotalCharges']

df[features]=scaler.fit_transform(df[features])

#Features and target
X= df.drop(columns='Churn')
y= df['Churn']

#Splitting data
X_train,X_test, y_train,y_test= train_test_split(X,y, test_size=0.2, random_state=42, stratify=y)

#Train Initial model
rf_model= RandomForestClassifier(random_state=42)
rf_model.fit(X_train,y_train)

#Evaluating 
y_pred_Init=rf_model.predict(X_test)

print(f'Accuracy of Random Forest Initial: {accuracy_score(y_test,y_pred_Init):.4f}')
print(f'Classification report of Random Forest initial \n{classification_report(y_test,y_pred_Init)}')

#Define parameter Distribution
param_dist={
    'n_estimators': np.arange(50,200,10),
    'max_depth': [None,5,10,15],
    'min_samples_split':[2,5,10,20],
    'min_samples_leaf':[1,2,4]
}

#Initialize RandomSearchCV
rand_search=RandomizedSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_distributions=param_dist,
    n_iter=30,
    scoring='accuracy',
    cv=5,
    n_jobs=-1
)

rand_search.fit(X_train,y_train)

#perform best params
print(f'RandomSearch best params: {rand_search.best_params_}')

#getting best model
best_model=rand_search.best_estimator_

#prediction and evaluation with best params
y_pred_best=best_model.predict(X_test)

print(f'best_model accuracy: {accuracy_score(y_test,y_pred_best):.4f}')
print(f'best_model classification report: \n {classification_report(y_test,y_pred_best)}')

#Evaluating with Cross validation 
cv_scores=cross_val_score(best_model,X ,y,cv=5,scoring='accuracy')

print(f'Cross Validation scores: {cv_scores}')
print(f'Cross Validation Scores Mean: {cv_scores.mean():.4f}')