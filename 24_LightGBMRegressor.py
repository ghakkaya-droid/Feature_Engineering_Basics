import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,PowerTransformer
from sklearn.model_selection import train_test_split,RandomizedSearchCV
from sklearn.metrics import r2_score,mean_squared_error
from lightgbm import LGBMRegressor
from scipy.stats import boxcox

import warnings

warnings.filterwarnings("ignore")

df = pd.read_csv("insurance.csv")
print(df.head())
print(df.info())

df["sex"] = df["sex"].map({"male":0,"female":1})
df["smoker"] = df["smoker"].map({"no":0,"yes":1})

#OneHotEncoding --> region
X=df.drop("charges",axis=1)
y = df["charges"]
X_train, X_test,y_train,y_test = train_test_split(X,y,test_size=0.25,random_state=15)

categorical_cols = ["region"]
preprocessor = ColumnTransformer(transformers=
                                 [
                                     ('cat',OneHotEncoder(drop='first',handle_unknown='ignore'),categorical_cols)
                                 ],remainder='passthrough'
                                 )
X_train = preprocessor.fit_transform(X_train)
X_test = preprocessor.transform(X_test)

model = LGBMRegressor()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)
print("LGBMRegressor Solutions")
print(r2_score(y_pred,y_test))
print(mean_squared_error(y_pred,y_test))
'''
'Hyperparameter tuning'
param_grid={
    "num_leaves" : [31, 50,70],
    "max_depth" : [-1,5,10],
    "learning_rate" : [0.01,0.05,0.1],
    "n_estimators" : [100,300,1000],
    "min_child_samples" : [10,20,30],
    "subsample" : [0.6,0.8,1],
    "reg_alpha":[0,0.5,1],
    "reg_lambda" :[0,0.5,1]
}

random_search = RandomizedSearchCV(
    estimator=LGBMRegressor(verbosity=-1),
    param_distributions=param_grid,
    cv=5,
    verbose=0,
    random_state=15,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

random_search.fit(X_train,y_train)
best_model = random_search.best_estimator_
y_pred_CV = best_model.predict(X_test)
print("Hyperparameter Tuning Solutions")
print(r2_score(y_pred_CV,y_test))
print(mean_squared_error(y_pred_CV,y_test))

'Let try with a transformation on the dependent feature'
y_train_transformed, lambda_y = boxcox(y_train)
model = LGBMRegressor()
model.fit(X_train,y_train_transformed)
y_pred_transformed = model.predict(X_test)

def inverse_boxcox (y,lambda_):
    if lambda_ == 0:
        return np.exp(y)
    else:
        return np.power(y*lambda_+1,1/lambda_)

y_pred_original = inverse_boxcox(y_pred_transformed,lambda_y)

print("Transformed method solutions")
print(r2_score(y_pred_original,y_test))
print(mean_squared_error(y_pred_original,y_test))
'''
def transformation_by_pt(y_train_org, X_train_org,
                         X_test_org, y_test_org):

    method = input("Please select Yeo-Johnson: 0 or Box-Cox: 1: ")

    if method == "0":
        method = "yeo-johnson"
    elif method == "1":
        method = "box-cox"
    else:
        raise ValueError("Invalid method selection")

    # X Transformation
    pt_X = PowerTransformer(
        method=method,
        standardize=False
    )

    X_train_transformed = pt_X.fit_transform(X_train_org)
    X_test_transformed = pt_X.transform(X_test_org)

    # y Transformation
    pt_y = PowerTransformer(
        method=method,
        standardize=False
    )

    y_train_transformed = pt_y.fit_transform(
        y_train_org.values.reshape(-1, 1)
    ).ravel()

    # Model Training
    model = LGBMRegressor(verbosity=-1)

    model.fit(X_train_transformed, y_train_transformed)

    # Prediction
    y_pred_transformed = model.predict(X_test_transformed)

    # Inverse Transformation
    y_pred_org = pt_y.inverse_transform(
        y_pred_transformed.reshape(-1, 1)
    ).ravel()

    # Performance Evaluation
    print("Transformation Method:", method)
    print("R2:", r2_score(y_test_org, y_pred_org))
    print("MSE:", mean_squared_error(y_test_org, y_pred_org))

    return y_pred_org, model, pt_X, pt_y

y_pred_org, model, pt_X, pt_y = transformation_by_pt(X_train_org=X_train,X_test_org=X_test,y_train_org=y_train,y_test_org=y_test)
