import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import ConfusionMatrixDisplay,r2_score
from sklearn.preprocessing import LabelEncoder,OrdinalEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LinearRegression,LogisticRegression
df=pd.read_csv('iris.csv')
print(df)
x=df[['sepal_length','petal_width']]
y=df['species']
model=LogisticRegression()
model.fit(x,y)
# print(model.predict(x))
print(model.predict_proba(x))
lin_val=np.dot(x,model.coef_[0])+model.intercept_[0]
sig_val=np.exp(lin_val)/(1+np.exp(lin_val))
print(sig_val)
# ConfusionMatrixDisplay.from_estimator(model,x,y)

# plt.show()