import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import minmax_scale
from sklearn.metrics import roc_curve,auc,ConfusionMatrixDisplay,RocCurveDisplay

df=pd.read_csv('wisc_bc_data.csv')
x=df.iloc[:,2:]
y=df['diagnosis']
x=pd.DataFrame(minmax_scale(x),columns=x.columns) 

x_train,x_test,y_train,y_test=train_test_split(x,y)
model=DecisionTreeClassifier()
model.fit(x_train,y_train)
# pre_pro=model.predict_proba(x_test)

# fpr,tpr,thresholds=roc_curve(y_test,pre_pro[:,1],pos_label='M')




model1=KNeighborsClassifier()
model1.fit(x_train,y_train)  
RocCurveDisplay.from_estimator(model,x_test,y_test)
RocCurveDisplay.from_estimator(model1,x_test,y_test)
plt.show()


# pre_pro1=model1.predict_proba(x_test)
# # print(pre_pro)
# pos_prob1=pre_pro[:,1]
# fpr_1,tpr_1,thresholds_1=roc_curve(y_test,pos_prob1,pos_label='M')
# print(fpr)
# print(tpr)
# print(thresholds)
# print(auc(fpr,tpr))
# print(auc(fpr_1,tpr_1))


# plt.plot(fpr,tpr,marker='*')


# plt.plot(fpr_1,tpr_1,marker='*')
# plt.show()