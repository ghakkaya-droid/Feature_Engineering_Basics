import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math
from scipy.stats import skew,boxcox
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PowerTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score,mean_squared_error

df = pd.read_csv("BostonHousing.csv")
print(df.head())
print(df.info())
print(df["rm"].isnull().sum())
print(df.describe())
df["rm"] = df["rm"].fillna(df["rm"].median())


def plot_all_histograms(df:pd.DataFrame,title_prefix=""):
    num_cols = df.select_dtypes(include=[np.number]).columns
    n_cols = 3
    n_rows = math.ceil(len(num_cols)/n_cols)

    plt.figure(figsize=(5*n_cols,4*n_rows))
    for i, col in enumerate(num_cols,1):
        plt.subplot(n_rows,n_cols,i)
        sns.histplot(df[col],kde=True,bins=10)
        plt.title(f"{title_prefix} {col}")
        plt.xlabel("")

    plt.tight_layout(pad=2.0, h_pad=3.0, w_pad=2.0)
    plt.show()

plot_all_histograms(df,title_prefix="Original")

'skew fonksiyonu ile verinin normal dağılımdan uzaklığını ölçme'
print(df.apply(skew))

'X ve y datasını oluşturma'
X = df.drop("medv",axis=1)
y = df["medv"]

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=15)

'Verinin Dönüşümü'
pt_X = PowerTransformer(method="yeo-johnson")
X_train_transformed = pt_X.fit_transform(X_train)
X_test_transformed = pt_X.transform(X_test)
column_names = X_train.columns.tolist()
X_train_transformed_df = pd.DataFrame(X_train_transformed,columns=column_names)
print(X_train.head())
print(X_train_transformed_df.head())

plot_all_histograms(X_train_transformed_df,title_prefix="Transformed")

'y datasını boxcox ile dönüştürme'
y_train_transformed, lambda_y = boxcox(y_train) #boxcox hem dönüşüm hem de lambda veririr
def inverse_boxcox(y,lambda_):
    if lambda_ == 0:
        return np.exp(y)
    else:
        return np.power(y*lambda_+1,1/lambda_)

'Lineer Regrasyon kullanarak Transform Edilmiş Data ile Edilmemiş data sonuşlarının karşılaştırması'
model = LinearRegression()
model.fit(X_train_transformed,y_train_transformed)
y_pred_transformed = model.predict(X_test_transformed)
y_pred_original = inverse_boxcox(y_pred_transformed,lambda_y)
print("Transformed Method Solutions")
print("R2 Score: ",r2_score(y_test,y_pred_original))
print("Mean Squared Error: ", mean_squared_error(y_test,y_pred_original))

model = LinearRegression()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)
print("Not Transformed Solutions")
print("R2 Score: ",r2_score(y_test,y_pred))
print("Mean Squared Error: ", mean_squared_error(y_test,y_pred))