import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split,GridSearchCV,KFold
from sklearn.neighbors import KNeighborsClassifier
df=pd.read_csv('fruits.csv')
x=df[['sphericity','weight']]
y=df['label']
# fold=KFold(4)
# print(fold)
# print(type(fold))
# cnt=0
# score=[]
# score_f=[]
# for i in range(1,20,2):
#  for tra_i,tes_i in fold.split(x):
#     cnt=cnt+1
#     x_train,x_test,y_train,y_test=x.iloc[tra_i],x.iloc[tes_i],y.iloc[tra_i],y.iloc[tes_i]
#     model=KNeighborsClassifier(i)
#     model.fit(x_train,y_train)
#     score_f.append(model.score(x_test,y_test))
#  score.append(np.mean(score_f))
#  score_f=[]
# print(cnt)
# print(score)
# plt.plot(range(1,20,2),score,marker='*')
# plt.show()
model=GridSearchCV(estimator=KNeighborsClassifier(),
                   param_grid={'n_neighbors':range(1,20,2),'weights':['uniform','distance'],'p':[1,2]},cv=4)
model.fit(x,y)
# print(model.cv_results_)
# print(type(model.cv_results_))
print(model.cv_results_['split0_test_score'])
print(model.cv_results_['split0_test_score'])
print(model.cv_results_['split0_test_score'])
print(model.cv_results_['split0_test_score'])