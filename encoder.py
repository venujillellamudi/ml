import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder,OrdinalEncoder
df=pd.read_csv('churn.csv')
del df['customerID']
# print(df.info())
ind_v=df[df['TotalCharges']==' '].index.values
df.drop(index=ind_v,inplace=True)
df.columns=[c.lower() for c in df.columns]
df['totalcharges']=df.totalcharges.astype('float32')
# encoder=LabelEncoder()
# encoder=OrdinalEncoder()

# encoder.fit(df['techsupport'])
# df['techsupport']=encoder.transform(df['techsupport'])
# df['techsupport']=encoder.fit_transform(df['techsupport'])
# print(df['techsupport'])

# encoder.transform(df['techsupport'])
# print(df.techsupport.value_counts())
# l=[]
# for c in df.iloc[3:5,:-1].columns:
#     if(df[c].dtype=='object'):
#         l.append(c)
# x=df[l]
# y=df['churn']
# x=encoder.fit_transform(df.iloc[:,:-1])

# x=pd.DataFrame(x,columns=df.iloc[:,:-1].columns)
# print(x['techsupport'])
# for i in l:
#     x[i]=encoder.fit_transform(x[i])
# print(x)
# x=df[['tenure','contract','paymentmethod','monthlycharges','totalcharges']]
# x=encoder.fit_transform(x)
# x=pd.DataFrame(x,columns=['tenure','contract','paymentmethod','monthlycharges','totalcharges'])
# model=DecisionTreeClassifier(criterion='entropy')
# x_train,x_test,y_train,y_test=train_test_split(x,y)
# model.fit(x_train,y_train)
# print(model.score(x_train,y_train),model.score(x_test,y_test))
# print(model.feature_importances_)
# print(model.feature_names_in_)
# plot_tree(model,feature_names=x.columns,class_names=model.classes_)
# plt.show()
# print(model.feature_names_in_[model.feature_importances_>0.04])

# fea_4=model.feature_names_in_[model.feature_importances_>0.04]


      


# x=df[['tenure','monthlycharges']]
# y=df['churn']
# x_train,x_test,y_train,y_test=train_test_split(x,y)
# model=DecisionTreeClassifier(criterion='entropy')
# model.fit(x_train,y_train)
# print(model.score(x_test,y_test),model.score(x_train,y_train))
# train_a=[]
# test_a=[]
# for i in range(1,11):
#     model=DecisionTreeClassifier(criterion='entropy',max_depth=i)
#     model.fit(x_train,y_train)
#     train_a.append(model.score(x_train,y_train))
#     test_a.append(model.score(x_test,y_test))
# plt.plot(range(1,11),train_a,marker='o')
# plt.plot(range(1,11),test_a,marker='o')
# plt.legend(['train','test'])
# plt.show()