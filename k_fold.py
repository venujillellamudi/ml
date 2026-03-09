import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.model_selection import train_test_split,KFold,LeaveOneOut,LeavePOut,RepeatedKFold,StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import ConfusionMatrixDisplay

df=pd.read_csv('fruits.csv')
model=DecisionTreeClassifier()
x=df[['sphericity','weight']]
y=df['label']
scores=[]

fold=StratifiedKFold(shuffle=True)
for i_train,i_test in fold.split(x,y):
    # print(i_train,i_test)
    print(y.iloc[i_train].value_counts(normalize=True))
    
    print(y.iloc[i_test].value_counts(normalize=True))



# fold=RepeatedKFold(n_splits=4,n_repeats=3)
# i=0
# for i_train,i_test in fold.split(x):
#     print(i_train,i_test)
#     i=i+1
# print(i)

# fold=LeavePOut(p=2)
# i=0
# for i_train,i_test in fold.split(x):
#     # print(i_train,i_test)
#     i=i+1
#     model.fit(x.iloc[i_train],y.iloc[i_train])
#     scores.append(model.score(x.iloc[i_test],y.iloc[i_test]))
# print(np.mean(scores))
# print(i)


# fold=LeaveOneOut()
# for i_train,i_test in fold.split(x):
    # print(i_train,i_test)
#     model.fit(x.iloc[i_train],y.iloc[i_train])
#     scores.append(model.score(x.iloc[i_test],y.iloc[i_test]))
# print(np.mean(scores))


# fold=KFold(shuffle=True)
# for i_train,i_test in fold.split(x):
#     model.fit(x.iloc[i_train],y.iloc[i_train])
#     scores.append(model.score(x.iloc[i_test],y.iloc[i_test]))
# print(np.mean(scores))
# for i_train,i_test in fold.split(x):
#     print(i_train)
#     print(i_test)
#     print('*****')


# x_train,x_test,y_train,y_test=train_test_split(x,y,random_state=1)

# x_train1,x_test1,y_train1,y_test1=train_test_split(x,y,random_state=2)

# print(set(y_test.index.values).intersection(set(y_test1.index.values)))