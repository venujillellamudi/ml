import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split,KFold,RepeatedKFold,StratifiedKFold,LeaveOneOut,LeavePOut
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score,balanced_accuracy_score,cohen_kappa_score,precision_score,recall_score
df=pd.read_csv('apples_and_oranges.csv')
x=df[['Weight','Size']]
y=df['Class']
print(y)
x_train,x_test,y_train,y_test=train_test_split(x,y)
model=DecisionTreeClassifier()
fol=KFold()
for i_tra,i_test in fol.split(x):
    x_train,x_test,y_train,y_test=x.iloc[i_tra],
    print(i_tra)
# model.fit(x_train,y_train)
# pre=model.predict(x_test)
# accs=accuracy_score(y_test,pre)
# print(accs)