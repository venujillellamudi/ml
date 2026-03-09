import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split,RepeatedKFold,KFold,LeaveOneOut,LeavePOut,StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score,balanced_accuracy_score,cohen_kappa_score

df=pd.read_csv('fruits.csv')

x=df[['weight','sphericity']]
y=df['label']
model=DecisionTreeClassifier()
kfold=RepeatedKFold(n_splits=4,n_repeats=2)
cnt=0
for i_tra,i_test in kfold.split(x):
    print(i_test)
    cnt=cnt+1
print(cnt)
# 
# kfold=StratifiedKFold(n_splits=4,shuffle=True)
# for i_tra,i_test in kfold.split(x,y):
#     x_train,x_test,y_train,y_test=x.iloc[i_tra],x.iloc[i_test],y.iloc[i_tra],y.iloc[i_test]
#     print(y_train.value_counts(normalize=True))
# leave=LeavePOut(p=2)
# cnt=0
# for i_tra,i_test in leave.split(x):
#     print(i_test)
#     cnt=cnt+1
# print(cnt)
# leave=LeaveOneOut()
# for i_tra,i_test in leave.split(x):
#      x_train,x_test,y_train,y_test=x.iloc[i_tra],x.iloc[i_test],y.iloc[i_tra],y.iloc[i_test]
#     #  print(x_train.shape,x_test.shape,y_train.shape,y_test.shape)
#      print(i_tra)
#      print(i_test)
#      print()