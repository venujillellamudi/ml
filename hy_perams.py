import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.model_selection import (train_test_split,KFold,LeaveOneOut,LeavePOut,RepeatedKFold,StratifiedKFold,
                                     GridSearchCV,RandomizedSearchCV
                                     )
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import ConfusionMatrixDisplay




df=pd.read_csv('fruits.csv')
x=df[['sphericity','weight']]
y=df['label']

model=RandomizedSearchCV(KNeighborsClassifier(),param_distributions={'n_neighbors':range(1,11,2),'weights':['uniform','distance'],'p':[1,2]},n_iter=5)
model.fit(x,y)

# model=GridSearchCV(KNeighborsClassifier(),param_grid={'n_neighbors':range(1,11,2),'weights':['uniform','distance'],'p':[1,2]})
# model.fit(x,y)
print(model.cv_results_.keys())
print(model.cv_results_['split0_test_score'])
print(model.best_params_)
print(model.best_score_)
print(model.cv_results_['params'])