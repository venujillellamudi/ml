import pandas as pd
import numpy as np
import seaborn as sn
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.preprocessing import OrdinalEncoder
encoder=OrdinalEncoder()
df=pd.read_csv('mushrooms.csv')
x=pd.DataFrame(encoder.fit_transform(df.iloc[:,1:]),columns=df.columns[1:])
y=df['class']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.25)
model=DecisionTreeClassifier(criterion="entropy")
model.fit(x_train,y_train)
ConfusionMatrixDisplay.from_estimator(model,x_test,y_test)
plt.show()