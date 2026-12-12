import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import classification_report, confusion_matrix
import lightgbm as lgb

'DATA SETİ Seaborn Üzerinden Alma'
df = sns.load_dataset("titanic")
print("Heads","-"*150,df.head(),sep="\n")
print("Info","-"*150,df.info(),sep="\n")
print("Data Shape","-"*150,df.shape,sep="\n")
print("Null Counts Before Dropping Columns","-"*150,df.isnull().sum(),sep="\n")
'DATA da Gereksiz kolonların silinmesi'
df = df.drop(["deck","embark_town","alive"],axis=1)
print("Null Counts After Dropping Columns","-"*150,df.isnull().sum(),sep="\n")
'Verisi Boş Satırları Medyan değeri ile doldurma'
df["age"] = df["age"].fillna(df["age"].median())
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])
print("Null Counts After Nafill","-"*150,df.isnull().sum(),sep="\n")
'Boolen Verileri Integer çevirme'
bool_cols = df.select_dtypes(include=["bool"]).columns.to_list()
print("Boolen Kolonlar listesi","-"*150,bool_cols,sep="\n")
for col in bool_cols:
    df[col] = df[col].astype(int)
print("Data Tipleri","-"*150,df.info(),sep="\n")

'X ve y nin tanımlanması ve model eğitimi'
X = df.drop("survived",axis=1)
y = df["survived"]
X_train, X_test, y_train_, y_test = train_test_split(X,y,test_size=0.25,random_state=15)

'OneHotEncoding'
categorical_cols = df.select_dtypes(exclude=["number"]).columns.to_list()
print("Kategorik Kolonlar Listesi",categorical_cols,sep="\n")
preprocessor = ColumnTransformer(transformers=
                                 [
                                     ("cat",OneHotEncoder(drop="first",handle_unknown="ignore"),categorical_cols)
                                 ],
                                 remainder="passthrough"
                                 )
X_train = preprocessor.fit_transform(X_train)
X_test = preprocessor.transform(X_test)
encoded_cols = preprocessor.get_feature_names_out()
X_train = pd.DataFrame(X_train, columns=encoded_cols)
X_test = pd.DataFrame(X_test, columns=encoded_cols)
print(X_test)

'Lightgbm Classifier Uygulaması'
clf = lgb.LGBMClassifier(verbosity = -1)
clf.fit(X_train,y_train_)
y_pred = clf.predict(X_test)
print(classification_report(y_pred,y_test))
print(confusion_matrix(y_pred,y_test))
'X_traindeki kolonların medeldeki önem sırası'
importances = clf.feature_importances_
feature_names = X_train.columns
feature_importance = pd.DataFrame(
    {
        "Feature":feature_names,
        "Importance":importances
    }
).sort_values(by="Importance",ascending=False)
print(feature_importance)

'''
'DATA SETTE EDA uygulaması ve veri görselleştirme'
sns.barplot(data=df, x="sex",y="survived")
plt.show()
print(df['sex'].value_counts())

sns.catplot(data=df, x="pclass",hue="survived",kind="count")
plt.show()

sns.histplot(data=df, x="age",hue="survived")
plt.show()
'''
