import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from functions import data_review,value_counter,numeric_encoding,calculate_model_metrics_reg
from sklearn.model_selection import train_test_split,RandomizedSearchCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor

print("="*30,"Data reading & review","="*30)
df=pd.read_csv('concrete_data.csv')
data_review(df)

zero_valu_list=['Blast Furnace Slag','Fly Ash','Superplasticizer']
for col in zero_valu_list:
    print("-"*60)
    print(df[col].value_counts())

#duplicated control
print(f"Dublicated data count: {len(df[df.duplicated()])}")
dublicated_idx_list = df[df.duplicated()].index.tolist()
print(dublicated_idx_list)
df = df.drop(dublicated_idx_list,axis=0)
print(f"Data Shape: {df.shape}")

print("="*30,"X,y definitions and Encoding","="*30)
X = df.drop('Strength',axis=1)
y = df['Strength']
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.25,random_state=15)
'''
#Manuel GradientBoost
tree_reg1 = DecisionTreeRegressor(max_depth=3)
tree_reg1.fit(X_train,y_train) #1.Regresyon eğitildi
y2 = y_train-tree_reg1.predict(X_train) #y2 hatalar
#second weaklearner
tree_reg2 = DecisionTreeRegressor(max_depth=4)
tree_reg2.fit(X_train,y2) #Train datasını Hatalar ile eğitiyoruz
y3 = y2-tree_reg2.predict(X_train)
tree_reg3 = DecisionTreeRegressor(max_depth=4)
tree_reg3.fit(X_train,y3)
y4 = y3 - tree_reg3.predict(X_train)
tree_reg4 = DecisionTreeRegressor(max_depth=3)
tree_reg4.fit(X_train,y4)
y5 = y4 - tree_reg4.predict(X_train)
y_pred = sum(tree.predict(X_test) for tree in (tree_reg1,tree_reg2,tree_reg3,tree_reg4))
print(y_pred) #Manuel eğitimdend geçenlerin toplamı sonucu oluşan test tarafındaki tahmin
mae_manuel,mse_manuel,score_manuel = calculate_model_metrics_reg(y_test,y_pred)
print(f"Socore: {score_manuel}")
y_list=[]
model_list =[]
tree_reg1 = DecisionTreeRegressor(max_depth=3)
tree_reg1.fit(X_train,y_train) #1.Regresyon eğitildi
y2 = y_train-tree_reg1.predict(X_train) #y2 hatalar
y_list.append(y2)
model_list.append(tree_reg1)
for idx in range(0,5):
    reg=DecisionTreeRegressor(max_depth=3)
    reg.fit(X_train,y_list[idx])
    y_reg=y_list[idx]-reg.predict(X_train,)
    y_list.append(y_reg)
    model_list.append(reg)
y_pred = sum(tree.predict(X_test) for tree in model_list)
mae_manuel,mse_manuel,score_manuel = calculate_model_metrics_reg(y_test,y_pred)
print(f"Socore: {score_manuel}")
'''
print("="*30,"Model Learning and Hypertuning","="*30)
#weak parameters
gbr = GradientBoostingRegressor(
    n_estimators=3,
    max_depth=3,
    learning_rate=0.1
)
gbr.fit(X_train,y_train)
y_pred = gbr.predict(X_test)
mae,mse,score = calculate_model_metrics_reg(y_test,y_pred)
print(f"Socore_weak: {score}")
#standart parameters
gbr = GradientBoostingRegressor()
gbr.fit(X_train,y_train)
y_pred = gbr.predict(X_test)
mae,mse,score = calculate_model_metrics_reg(y_test,y_pred)
print(f"Socore_default: {score}")
#Hypertuning parameters
params = {
    "n_estimators":[100,150,200,300,500],
    "max_depth":[3,4,5],
    "loss":["squared_error", "absolute_error", "huber", "quantile"],
    "learning_rate":[0.01,0.1,0.5]
}
rscv = RandomizedSearchCV(
    estimator=GradientBoostingRegressor(),
    param_distributions=params,
    cv=5)

rscv.fit(X_train,y_train)
print(rscv.best_params_)
y_pred=rscv.predict(X_test)
mae,mse,score = calculate_model_metrics_reg(y_test,y_pred)
print(f"Socore_hyperparameter_tuning: {score}")