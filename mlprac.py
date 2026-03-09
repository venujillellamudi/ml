# import pandas as pd 
# import seaborn as sns 
# import numpy as np
# import matplotlib.pyplot as plt
# from sklearn.model_selection import train_test_split
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.metrics import 
# from sklearn.model_selection import train_test_
# print(sns.get_dataset_names())
# df=sns.load_dataset('tips')
# print(df)
# x=df[['total_bill','tip']]
# y=df[['time']]
# print(x,y)
# df=pd.read_csv('fruit_classification_dataset.csv')
# df.rename(columns={'size (cm)':'size','weight (g)':'weight'},inplace=True)
# print(df)
# print(df['fruit_name'].value_counts())
# df.info()
# print(df['size'].count(),df['weight'].count())
# plt.scatter('size','weight',data=df[df['fruit_name']=='apple'],label='apple')
# plt.scatter('size','weight',data=df[df['fruit_name']=='orange'],label='orange')
# plt.xlabel('size')
# plt.ylabel('weight')
# plt.legend()
# plt.show()
# import pandas as pd 
# import seaborn as sns 
# import numpy as np
# import matplotlib.pyplot as plt
# from sklearn.model_selection import train_test_split
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.metrics import accuracy_score 
# from sklearn.tree import DecisionTreeClassifier,plot_tree,export_text
# from sklearn.metrics import accuracy_score,confusion_matrix,ConfusionMatrixDisplay
# from sklearn.metrics import ConfusionMatrixDisplay,confusion_matrix
# df=pd.read_csv('apples_and_oranges.csv') 
# x=df[['Size','Weight']]
# y=df[['Class']]
# print(df)
# m=train_test_split(x,y)
# print(m)
# print(type(m),len(m))
# x_train,x_test,y_train,y_test=train_test_split(x,y)
# print(x_train,x_test,y_train,y_test)
# model=DecisionTreeClassifier()
# x=[10,20,30,40]
# y=[10,20,30,40]
# print((x==y))
# print(x_train.index==y_train.index)
# print(x_test.index==y_test.index)
# model.fit(x_train,y_train)
# predict_l=model.predict(x_test)
# a_score=accuracy_score(y_test,predict_l)
# print(a_score)
# print(model.score(x_train,y_train),model.score(x_test,y_test))
# df.rename(columns={'Weight':'weight','Size':'size','Class':'class'},inplace=True)
# print(df)
# x=df[['weight','size']]
# y=df[['class']]
# x_train,x_test,y_train,y_test=train_test_split(x,y)
# model=DecisionTreeClassifier(criterion='entropy')
# model.fit(x_train ,y_train)
# model.predict(x_test)
# pred_l=model.predict(x_test)
# plot_tree(model,feature_names=x.columns,class_names=model.classes_)
# plt.show()
# print(export_text(model,feature_names=x.columns,show_weights=True))
# print(export_text(model,feature_names=x.columns,show_weights=True,))
# print(model.get_depth(),model.get_n_leaves(),model.get_params())
# print(confusion_matrix(y_test,pred_l))
# ConfusionMatrixDisplay.from_estimator(model,x_test,y_test)
# ConfusionMatrixDisplay.from_predictions(y_test,pred_l)
# plt.show()
import pandas as pd
# import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
# df=pd.read_csv('iris.csv') 
# print(df.groupby('species').count())
# print(df)
# plt.scatter('sepal_length','sepal_width',data=df[df['species']=='setosa'],c='g')
# plt.scatter('sepal_length','sepal_width',data=df[df['species']=='versicolor'],c='r')
# plt.show()
# sns.swarmplot(data=df,x='sepal_length',y='sepal_width',hue='species')
# sns.swarmplot(data=df,y='sepal_width',hue='species')
# sns.swarmplot(data=df,x='sepal_length',hue='species')
# plt.show()
# print(sns.get_dataset_names())
# df=sns.load_dataset('iris')
# # print(df.groupby('species').size())
# plt.figure(figsize=(15,15))
# # sns.scatterplot(x='sepal_length',y='sepal_width',data=df,hue='species',palette='cool')
# # sns.scatterplot(x='sepal_length',y='sepal_width',data=df,size='species')
# # sns.scatterplot(x='sepal_length',y='sepal_width',data=df,s=200)
# # sns.scatterplot(x='sepal_length',y='sepal_width',data=df,s=200,alpha=0.8)
# # sns.scatterplot(x='sepal_length',y='sepal_width',data=df,style='species',hue='species',s=200)
# plt.show()

import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import ConfusionMatrixDisplay
# df=sns.load_dataset('iris')
# print(df)
# sns.pairplot(df,hue='species')
# plt.show()
# x=df[['petal_length','petal_width']]
# # print(x)
# y=df[['species']]
# # print(y)
# x_train,x_test,y_train,y_test=train_test_split(x,y)
# model=DecisionTreeClassifier(criterion='entropy')
# model.fit(x_train,y_train)
# print(model.score(x_train,y_train),model.score(x_test,y_test))
# pred_l=model.predict(x_test)
# ConfusionMatrixDisplay.from_estimator(model,x_test,y_test)
# ConfusionMatrixDisplay.from_predictions(pred_l,y_test)
# plot_tree(model)
# plt.show()
# df= pd.read_csv('churn.csv')
# print(df.columns)
# df.columns=[c.lower() for c in df.columns]
# print(df.columns)
# df.drop(index=df[df['tenure']==0].index.values,inplace=True)
# print(df)
# print(df.info())
# df['totalcharges']=df['totalcharges'].astype('float32')
# print(df.info())
# print(df[df['totalcharges']==' '])
# print(df.info())
# print(df[df['tenure']==0]['tenure'].count())
# print(df)
# del df['customerid']
# print(df['totalcharges'].dtype)
# df['totalcharges']=df['totalcharges'].astype('float32')
# df['tenure']=df['tenure'].astype('object')

# print(df.info())
# df['tenure']=df['tenure'].astype('int64')
# print(df.info())
# print(df[df['totalcharges']==0])
# print(df[df['tenure']==0])
# print(df[df['tenure']==0]['tenure'].index.values)
# df.drop(index=df[df['tenure']==0]['tenure'].index.values,inplace=True)
# df['totalcharges']=df['totalcharges'].astype('float64')
# print(df.info())
# print(df)
# a=pd.Series([10,20,30,'10.30'])
# print(a)
# print(a.dtype)
# a=a.astype('int64')
# print(a.dtype)
# df= pd.read_csv('churn.csv')
# # print(df.columns)
# df.columns=[c.lower() for c in df.columns]
# # print(df.columns)
# df.drop(index=df[df['tenure']==0].index.values,inplace=True)
# print(df)
# x=df[['tenure','monthlycharges']]
# print(x)
# y=df[['churn']]
# print(y)
# sns.scatterplot(data=df,x='tenure',y='monthlycharges',hue='churn')
# plt.show()
# x_train,x_test,y_train,y_test=train_test_split(x,y)
# model=DecisionTreeClassifier(criterion='entropy')
# model.fit(x_train,y_train)
# print(model.score(x_train,y_train),model.score(x_test,y_test))
# # print(y.value_counts())
# print(y_train.value_counts())
# print(y_test.value_counts())
df= pd.read_csv('churn.csv')
# df1=df[df['tenure']<=32]
# df1.columns=[c.lower() for c in df1.columns]
# x=df1[['tenure','monthlycharges']]
# print(x)
# y=df1[['churn']]
# print(y)
# sns.scatterplot(data=df1,x='tenure',y='monthlycharges',hue='churn')
# plt.show()
# x_train,x_test,y_train,y_test=train_test_split(x,y)
# model=DecisionTreeClassifier(criterion='entropy')
# model.fit(x_train,y_train)
# print(model.score(x_train,y_train),model.score(x_test,y_test))
# print(y.value_counts())
# print(y_train.value_counts())
# print(y_test.value_counts())
df= pd.read_csv('churn.csv')
df.columns=[c.lower() for c in df.columns]
print(df.isna().sum())
df.drop(index=df[df['tenure']==0].index.values,inplace=True)
df['totalcharges']=df['totalcharges'].astype('float32')
df.pop('customerid')
# print(df)
print([c.lower() for c in df.columns[:-1]])
# df.columns=['customerid', 'gender', 'seniorcitizen', 'partner', 'dependents', 'tenure', 'phoneservice', 
#             'multiplelines', 'internetservice', 'onlinesecurity', 'onlinebackup', 'deviceprotection', 
#             'techsupport', 'streamingtv', 'streamingmovies', 'contract', 'paperlessbilling', 'paymentmethod',
#               'monthlycharges', 'totalcharges', 'churn']
# df.rename(columns={'customerID':'customerid'},inplace=True)
# del df['customerid']
# x=df[[y for y in df.columns if( df[y].dtype=='object')]]
# print([y for y in df.columns if( df[y].dtype=='object')])
# obj_col=['customerid', 'gender', 'partner', 'dependents', 'phoneservice', 
#    'multiplelines', 'internetservice', 'onlinesecurity', 'onlinebackup', 
#    'deviceprotection', 'techsupport', 'streamingtv', 'streamingmovies', 'contract',
#      'paperlessbilling', 'paymentmethod', 'totalcharges', 'churn']
# x=df[['customerid', 'gender', 'partner', 'dependents', 'phoneservice', 
#       'multiplelines', 'internetservice', 'onlinesecurity', 'onlinebackup',
#         'deviceprotection', 'techsupport',
#        'streamingtv', 'streamingmovies', 'contract', 
#        'paperlessbilling', 'paymentmethod', 'totalcharges', 'churn']]
x=df[[c.lower() for c in df.columns[:-1] if df[c].dtype=='object']]
print(x)
# print(x)
# print(df)















