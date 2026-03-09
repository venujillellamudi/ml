import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder,OrdinalEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import minmax_scale
df=pd.read_csv('wisc_bc_data.csv')
x=df[['radius_worst','texture_worst','points_worst']]
y=df['diagnosis']
# model=DecisionTreeClassifier()
# model.fit(x,y)
# print(model.feature_importances_)

# print(model.feature_names_in_[model.feature_importances_>=0.05])





# x=df[['radius_mean','radius_worst']]
# y=df['diagnosis']
x_train,x_test,y_train,y_test=train_test_split(x,y,stratify=df['diagnosis'])
model=KNeighborsClassifier()
model.fit(x_train,y_train)
ConfusionMatrixDisplay.from_estimator(model,x_test,y_test)
plt.show()
# print(y_train.value_counts(normalize=True),y_test.value_counts(normalize=True))
# print(df['diagnosis'].value_counts(normalize=True))
# sns.swarmplot(data=df,x='concavity_mean',y='concavity_worst',hue='diagnosis')
# print(df.columns)
# plt.show()