import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns

# df=sns.load_dataset('tips')
# columns=df.columns
# x=df[[columns[0],columns[1]]]
# y=df['sex']
# x_train,x_test,y_train,y_test=train_test_split(x,y,random_state=5)
# print(x_train)
# print(y_train)
# np.random.seed(125)
# print(np.random.randint(1,10,5))
# print(sns.get_dataset_names())
# nda=np.array([10,20,30,40,50]) 
# nda1=np.array([100,200,300,400,500])
# res=pd.DataFrame(nda)
# print(res)
# s1=pd.Series(nda)
# s2=pd.Series(nda1)
# print(set(s1.index.values).difference(set(s2.index.values)))
# print(df['Class'].value_counts())
# print(df.count())
# print(df.groupby('Class').count())

# plt.scatter(df['Weight'],df['Size'])
# plt.show()

# plt.scatter('Weight','Size',data=df[df['Class']=='apple'],label='apple')
# plt.scatter('Weight','Size',data=df[df['Class']=='orange'],label='orange')
# plt.legend()
# plt.show()
# print(df)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree,export_text
from sklearn.metrics import accuracy_score

df=pd.read_csv('apples_and_oranges.csv')
X=df[['Weight','Size']]
y=df['Class']
X_train,X_test,y_train,y_test=train_test_split(X,y,random_state=5)

model=DecisionTreeClassifier(criterion="entropy")
model.fit(X_train,y_train)
predict=model.predict(X_test)
print(accuracy_score(y_test,predict))

# print(predict)
# def predict(s):
#     if s<=4.97:
#         return "orange"
#     else:
#         return "apple"

# predict_l=[predict(s) for w,s in X_test.values]
# print((y_test==predict_l).sum())
# a_score=(y_test==predict_l).sum()/len(y_test)
# print(a_score)


# print(export_text(model,feature_names=X.columns,show_weights=True,))
# print(model.get_depth(),model.get_n_leaves(),model.get_params())
plot_tree(model,feature_names=X.columns,class_names=model.classes_,filled=True
)
plt.show()
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree,export_text
from sklearn.metrics import accuracy_score,confusion_matrix,ConfusionMatrixDisplay

df=pd.read_csv('apples_and_oranges.csv')
X=df[['Weight','Size']]
y=df['Class']
X_train,X_test,y_train,y_test=train_test_split(X,y)
print(df.groupby('Class').count())
# model=DecisionTreeClassifier(criterion="entropy")
# model.fit(X_train,y_train)
# plot_tree(model,feature_names=X.columns,class_names=model.classes_)
# print(model.get_depth(),model.get_n_leaves())
# plt.show()
# print(model.score(X_test,y_test),model.score(X_train,y_train))
# pred_l=model.predict(X_test)
# ConfusionMatrixDisplay.from_estimator(model,X_test,y_test)
# ConfusionMatrixDisplay.from_predictions(y_test,pred_l,)
# plt.show()
# print(accuracy_score(y_test,pred_l))
# print(confusion_matrix(y_test,pred_l))
# predict=model.predict(X_test)
# print(accuracy_score(y_test,predict))


#swarmplot

sns.swarmplot(df,x='Weight',y='Size',hue='Class')
plt.show()





