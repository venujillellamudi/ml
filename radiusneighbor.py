import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.model_selection import train_test_split
from sklearn.neighbors import RadiusNeighborsClassifier
from sklearn.metrics import ConfusionMatrixDisplay
# df=pd.read_csv("apples_and_oranges.csv")
# x_train,x_test,y_train,y_test=train_test_split(df[['Weight','Size']],df['Class'])
# model=RadiusNeighborsClassifier(radius=1)
# model.fit(x_train,y_train)
# print(model.score(x_test,y_test))
# model.fit(df[['Weight','Size']],df['Class'])
# print(model.score(df[['Weight','Size']],df['Class']))
# print(model.get_params())

df=pd.read_csv('apples_and_oranges.csv')
# # print(df)
# print(df.info())
x_train,y_train,x_test,y_test=train_test_split(df[['weight','size']],df['class'])
model=RadiusNeighborsClassifier()
model.fit(x_train,y_train)
print(model.score(x_test,y_test))