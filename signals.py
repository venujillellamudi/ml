import pandas as pd
import numpy as np
import seaborn as sn
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import ConfusionMatrixDisplay

df=pd.read_csv('signals.csv')
x=df[df['sample']=='train']
z=df[df['sample']=='test']
x_train=x.iloc[:,3:]
y_train=x['sign_type']
x_test=z.iloc[:,3:]
y_test=z['sign_type']
model=DecisionTreeClassifier(criterion='entropy')
model.fit(x_train,y_train)
# print(model.score(x_test,y_test))
ConfusionMatrixDisplay.from_estimator(model,x_test,y_test)
plt.show()