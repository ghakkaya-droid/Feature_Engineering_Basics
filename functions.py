import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix


def data_info(data):
    result=pd.DataFrame({
        "Columns": data.columns,
        "Non-Null Count": data.notnull().sum().values,
        "Null Count": data.isnull().sum().values,
        "Null Percent": ((data.isnull().sum().values/len(data))*100).round(2),
        "Dtype": data.dtypes.values})
    print("-"*60)
    print(f"Data_shape: {data.shape}")
    print("-"*60)
    return result

def delete_colmns_from_list(column_list,*columns_to_delete):
    for column in columns_to_delete:
        if column in column_list:
            column_list.remove(column)
    return column_list

def column_unique(df):
    column_list = list(df.columns)
    result_list = []
    for col in column_list:
        unique_list_len = len(df[col].unique())
        duplicated_list_count = df[col].duplicated().sum()
        result_list.append([col,unique_list_len,duplicated_list_count])
    result=pd.DataFrame(
        result_list,
        columns=["Column","Unique_Count","Duplicate_Count"]
    )
    return result


def data_review(data:pd.DataFrame):
    print(data.columns)
    print(data.head())
    print(data_info(data))
    print(data.describe())

def value_counter(data:pd.DataFrame,col):
    print("-"*100)
    print(data[col].value_counts())
    print(f"Unique value count: {len(data[col].value_counts())}")
    print("-"*100)

def value_counter_df(data:pd.DataFrame):
    unique_list = []
    for col in data.columns:
        unique_count = data[col].nunique()
        unique_list.append({
            "column":col,
            "unique_count":unique_count
        })
    unique_df = pd.DataFrame(unique_list)
    print(unique_df)
    return unique_df

def numeric_encoding (data:pd.DataFrame,col):
    print("{col} column unique values:")
    print(data[col].value_counts())
    keys_list = data[col].value_counts().index.tolist()
    user_input = input("Define the indices based on the order of unique values with comma")
    value_list = user_input.split(",")
    dictionary = dict(zip(keys_list,value_list))
    data[col] = data[col].replace(dictionary)

def calculate_model_metrics_reg (true,predict):
    mae = mean_absolute_error(true,predict)
    mse = mean_squared_error(true,predict)
    rmse = np.sqrt(mean_squared_error(true,predict))
    score_r2 = r2_score(true,predict)
    return mae,rmse,score_r2

def calculate_model_metrics_cls (true,predict):
    cls_report = classification_report(true,predict)
    acc_score = accuracy_score(true,predict)
    conf_matrix = confusion_matrix(true,predict)
    return cls_report,acc_score,conf_matrix 

def correlation_for_dropping(df,threshold):
    column_to_drop = set()
    corr = df.corr()
    for i in range(len(corr.columns)):
        for j in range(i):
            if abs(corr.iloc[i,j]) > threshold:
                column_to_drop.add(corr.columns[i])
    return column_to_drop