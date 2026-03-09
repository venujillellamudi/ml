import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree,export_text
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder,OrdinalEncoder
from sklearn.metrics import accuracy_score,confusion_matrix,ConfusionMatrixDisplay
# import matplotlib.pyplot as plt
# df_test=pd.DataFrame({'Height':np.random.randint(50,80,1000),'Weight':np.random.randint(60,300,1000),
# 'Gender':np.random.choice(['Male','Female'],size=1000)})
# print(df_test)
# # print(np.random.choice(['m','f','o','x','y'],size=3,replace=False))
# sns.scatterplot(data=df_test,x='Height',y='Weight',hue='Gender')
# plt.show()
# df=sns.load_dataset('iris')
# print(df.info())
# print(iris)
# sns.pairplot(df,hue=df['species'])
# plt.show()
# x=df[['petal_width','petal_length']]
# y=df[['species']]
# x_train,x_test,y_train,y_test=train_test_split(x,y)
# model=DecisionTreeClassifier()
# model.fit(x_train,y_train)
# print(model.score(x_train,y_train))
# print(model.score(x_test,y_test))
# print(df['sepal_length'].isna().sum())
# for i in df.columns:
#     print(f'{i}:{df[i].isna().sum()}')
# print(df.isna().sum())
df=pd.read_csv('churn.csv')
# print(df)
# print(df.info())
# print(df.isna().sum())
# print((df.TotalCharges==' ').index)
# print(df[df.TotalCharges==' '])
df.drop(index=df[df.TotalCharges==' '].index,inplace=True)
# print(df)

# print(np.arange(10).astype('bool'))
df.TotalCharges=df.TotalCharges.astype('float64')
# print(df.info())
df.columns=[c.lower() for c in df.columns]
# print(df.head(10))
# print(df.info())  
# print(df['churn'].value_counts(normalize=True)) #   df['x']    'roger'.upper().len()
# sns.swarmplot(data=df,x='totalcharges',hue='churn')
# plt.show()
# print(df[['tenure','totalcharges','monthlycharges']])
# sns.swarmplot(data=df.sample(1000),x='monthlycharges',hue='churn')
# plt.show()
# sns.countplot(data=df,x='churn',hue='internetservice')
# plt.show()
# print(df.columns)
x=df.iloc[:,1:20]
y=df['churn']
# encoder=OrdinalEncoder()
# print(encoder.fit_transform(x))
# df=pd.DataFrame(encoder.fit_transform(x),columns=x.columns)
# print(df.head(10))
# print(x.columns)
# print(x.info())
encoder=LabelEncoder()
for i in ['gender','partner','dependents',
       'phoneservice', 'multiplelines', 'internetservice', 'onlinesecurity',
       'onlinebackup', 'deviceprotection', 'techsupport', 'streamingtv',
       'streamingmovies', 'contract', 'paperlessbilling', 'paymentmethod']:
    

 x[i]=encoder.fit_transform(x[i])
 
# print(x.info())
x_train,x_test,y_train,y_test=train_test_split(x,y)
model=DecisionTreeClassifier()
model.fit(x_train,y_train)
print(model.feature_importances_)
print(model.feature_names_in_)
# print(model.feature_names_in_)
# print(x['tenure'])
# print(x)
fa=model.feature_importances_>=0.10
print(x.columns[fa])