import pandas as pd  
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split,KFold,GridSearchCV,RandomizedSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

df=pd.read_csv('fruits.csv')
x=df[['sphericity','weight']]
y=df['label']

# fold=KFold(4)
# score_f=[]
# score=[]
# for i in range(1,20,2):
#  for tra_i,tes_i in fold.split(x):
#     x_train,x_test,y_train,y_test=x.iloc[tra_i],x.iloc[tes_i],y.iloc[tra_i],y.iloc[tes_i]
#     model=KNeighborsClassifier(i)
#     model.fit(x_train,y_train)
#     score_f.append(model.score(x_test,y_test))
#  score.append(np.mean(score_f))
#  score_f=[]
# plt.plot(range(1,20,2),score)
# plt.show()



# model=GridSearchCV(estimator=KNeighborsClassifier(),
#                    param_grid={'n_neighbors':range(1,20,2),'weights':['uniform','distance'],'p':[1,2]},cv=4)


# model=RandomizedSearchCV(estimator=KNeighborsClassifier(),
#                    param_grid={'n_neighbors':range(1,20,2),'weights':['uniform','distance'],'p':[1,2]},cv=4)
# model.fit(x,y)

# results=model.cv_results_
# print(results.keys())
# print(results['split0_test_score'])
# print(results['split1_test_score'])
# print(results['split2_test_score'])
# print(results['split3_test_score'])
# print(results['split4_test_score'])
# print(results['mean_test_score'])
# print(results['rank_test_score'])
# print(results['params'])




# print(model.best_params_,model.best_score_)


# model=RandomizedSearchCV(estimator=DecisionTreeClassifier(),
#                          param_distributions={'criterion':['gini','entropy','log_loss'],
#                                               'splitter':['best','random'],
#                                               'min_samples_split':range(1,6)},)
# print(model.best_params_)