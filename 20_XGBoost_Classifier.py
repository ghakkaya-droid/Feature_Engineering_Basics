import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from functions import data_review,calculate_model_metrics_cls,value_counter_df

print("="*30,"Data reading & review","="*30)
df = pd.read_csv('Skyserver.csv')
data_review(df)
value_counter_df(df)

print ("columns to drop")
columns_to_drop = ["objid","specobjid","rerun","camcol","field","run"]
print(f"colmns to drop: {columns_to_drop}")
df.drop(columns_to_drop,axis=1,inplace=True)
print(df.shape)