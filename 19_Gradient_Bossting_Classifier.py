import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from functions import data_review,calculate_model_metrics_cls,correlation_for_dropping
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix

print("="*30,"Data reading & review","="*30)
df=pd.read_csv("heart.csv")
data_review(df)
#Data counts
for col in df.columns:
    print("-"*60)
    print(df[col].value_counts())
'''
#histogram dağılımı
df.hist(bins=40,figsize=(15,10))
plt.show()
'''

#duplicated control
print(f"Dublicated data count: {len(df[df.duplicated()])}")
dublicated_idx_list = df[df.duplicated()].index.tolist()
print(dublicated_idx_list)
df = df.drop(dublicated_idx_list,axis=0)
print(f"Data Shape: {df.shape}")

print("="*30,"X,y definitions and Encoding","="*30)
X = df.drop('target',axis=1)
y = df['target']
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=15)

#corelasyonu birbiri ile yüksek olan kolonların incelenmesi
print("="*30,"GradientBoosting Outputs","="*30)
columns_dropping = correlation_for_dropping(X_train,0.55)
print(columns_dropping)

#Gradiant Classifier
gb = GradientBoostingClassifier()
gb.fit(X_train,y_train)
y_pred = gb.predict(X_test)
cls_report,acc_score,conf_matrix = calculate_model_metrics_cls(y_test,y_pred)
print(cls_report)
print(conf_matrix)

print("="*30,"GradiantBoosting Hyperparameter Tuning","="*30)
parameters = {
    "loss":['log_loss','exponential'],
    "learning_rate":[0.01,0.05,0.1],
    "n_estimators":[100,150,180,200],
    "max_depth":[3,4,5],
    "subsample":[0.8,1]
}
grid_search = GridSearchCV(
    estimator=GradientBoostingClassifier(),
    param_grid=parameters,
    cv=5,
    n_jobs=-1,
    verbose=1)
grid_search.fit(X_train,y_train)
print(f"Best Parameters \n {grid_search.best_params_}")
y_pred_grid=grid_search.predict(X_test)
cls_report,acc_score,conf_matrix = calculate_model_metrics_cls(y_test,y_pred_grid)
print(cls_report)
print(conf_matrix)




