import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import ConfusionMatrixDisplay,r2_score
from sklearn.preprocessing import LabelEncoder,OrdinalEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import minmax_scale
from sklearn.linear_model import LinearRegression
df=pd.read_csv('insurance.csv')
df=pd.get_dummies(df,columns=['sex','smoker','region'],dtype='int16')
df['bmi30']=df['bmi'].apply(lambda x: 1 if x>=30 else 0)
df['smokerbmi']=df.apply(lambda x: 1 if (x['smoker_yes']==1) and (x['bmi30']==1) else 0 ,axis=1)
# print(df['bmi30'])
print(df)
model=LinearRegression()
model.fit(df[['age','smokerbmi','smoker_yes','bmi30','children' ,'region_northwest','region_southeast','sex_male']],df['expenses'])
print(model.score(df[['age','smokerbmi','smoker_yes','bmi30','children','region_northwest','region_southeast','sex_male']],df['expenses']))
pre=model.predict(df[['age','smokerbmi','smoker_yes','bmi30','children','region_northwest','region_southeast','sex_male']])
print(model.coef_,model.intercept_)
plt.scatter(x=df.age,y=pre)
plt.scatter(data=df,x='age',y='expenses')
# plt.show()
r_score=r2_score(df['expenses'],pre)
# print(r_score)
ar_score=1-(1-r_score)*(1339-1)/(1339-5-1)
print(ar_score)
# print(df['expenses'].count())