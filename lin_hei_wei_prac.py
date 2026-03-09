import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import ConfusionMatrixDisplay,r2_score
from sklearn.preprocessing import LabelEncoder,OrdinalEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LinearRegression 
df=pd.read_csv('weight-height.csv')

# x=df[['height']]
# y=df['weight']
df=pd.get_dummies(df,columns=['gender'],dtype='int16')
x=df[['height','gender_Male','gender_Female']]
y=df['weight']
# print(df)
model=LinearRegression()
model.fit(x,df['weight'])
pre=model.predict(x)
print(model.coef_,model.intercept_)
# plt.scatter(x=df['height',],y=df['weight'])
# plt.scatter(x=df['height'],y=pre)
plt.scatter(x=df['height'],y=pre)
plt.show()

