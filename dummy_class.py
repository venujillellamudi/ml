import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (ConfusionMatrixDisplay,precision_score,
recall_score,f1_score,accuracy_score,balanced_accuracy_score,cohen_kappa_score)
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
df=pd.read_csv('fruits.csv')
x=df[['sphericity','weight']]
y=df['label']
x_train,x_test,y_train,y_test=train_test_split(x,y)
model=DummyClassifier(strategy='constant',constant='Orange')
model.fit(x_train,y_train)
pre=model.predict(x_test)
print(accuracy_score(y_test,pre))
print(balanced_accuracy_score(y_test,pre))
print(cohen_kappa_score(y_test,pre))
print(recall_score(y_test,pre,pos_label='Apple'))
print(precision_score(y_test,pre,pos_label='Apple'))
ConfusionMatrixDisplay.from_predictions(y_test,pre)
plt.show()