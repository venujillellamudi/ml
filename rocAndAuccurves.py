import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sb
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score,balanced_accuracy_score,
                              cohen_kappa_score,precision_score,recall_score,f1_score,
                              ConfusionMatrixDisplay)
from sklearn.dummy import DummyClassifier
df=pd.read_csv('apples_and_oranges.csv')
x=df[['Size','Weight']]
y=df['Class']
x_train,x_test,y_train,y_test=train_test_split(x,y)
print(y_train.value_counts(normalize=True))
model=DummyClassifier(strategy='constant',constant='orange')
model.fit(x_train,y_train)
pre=model.predict(x_test)
print(pre)
# print(pre.value_counts(normalize=True))
# model=DecisionTreeClassifier()
# model.fit(x_train,y_train)
# pre=np.array(['orange']*10)
# print(accuracy_score(y_test,pre),balanced_accuracy_score(y_test,pre))
# print(cohen_kappa_score(y_test,pre),precision_score(y_test,pre,pos_label='orange'))
# print(recall_score(y_test,pre,pos_label='orange'),f1_score(y_test,pre,pos_label='orange'))
# p_score=precision_score(y_test,pre,pos_label='apple')
# r_score=recall_score(y_test,pre,pos_label='apple')
# print(2*p_score*r_score/(p_score+r_score),f1_score(y_test,pre,pos_label='apple'))

# ConfusionMatrixDisplay.from_predictions(y_test,pre)
# plt.show()
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from sklearn.model_selection import train_test_split
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.metrics import accuracy_score,balanced_accuracy_score,ConfusionMatrixDisplay,cohen_kappa_score,precision_score,recall_score
# import seaborn as sb
# df=sb.load_dataset('iris')
# df=pd.read_csv('apples_and_oranges.csv')
# x=df[['Weight','Size']]
# y=df['Class']
# # x=df[['petal_width','sepal_length']]
# # y=df['species']
# # x_train,x_test,y_train,y_test=train_test_split(x,y)
# # model=DecisionTreeClassifier(criterion='entropy')
# # model.fit(x_train,y_train)
# # pre=model.predict(x_test)
# # ConfusionMatrixDisplay.from_predictions(y_test,pre)
# #  assco=balanced_accuracy_score(y_test,pre)
# #  print(assco)
# #  plt.show()
# x=df[['Weight','Size']]
# y=df['Class']
# x_train,x_test,y_train,y_test=train_test_split(x,y)
# model=DecisionTreeClassifier(criterion='entropy')
# model.fit(x_train,y_train)
# pre=model.predict(x_test)

# pre=np.array(['apple']*10)
# ascore=accuracy_score(y_test,pre)
# ascore_b=balanced_accuracy_score(y_test,pre)
# print(ascore,ascore_b,cohen_kappa_score(y_test,pre),precision_score(y_test,pre,pos_label='orange'),recall_score(y_test,pre,pos_label='orange'))
# ConfusionMatrixDisplay.from_predictions(y_test,pre)
# plt.show()
import numpy as np
import pandas as pd 
import seaborn as sb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score,balanced_accuracy_score,ConfusionMatrixDisplay,cohen_kappa_score,precision_score,recall_score
# df=pd.read_csv('apples_and_oranges.csv')
# x=df[['Weight','Size']]
# y=df[['Class']]
# x_train,x_test,y_train,y_test=train_test_split(x,y)
# model=DecisionTreeClassifier(criterion='entropy')
# model.fit(x_train,y_train)
# pre=model.predict(x_test)
# ConfusionMatrixDisplay.from_predictions(y_test,pre)
# pre=np.array(['orange']*10)

# ascore=accuracy_score(y_test,pre)
# ascore_b=balanced_accuracy_score(y_test,pre)
# print(ascore,ascore_b,cohen_kappa_score(y_test,pre),precision_score(y_test,pre,pos_label='orange'),recall_score(y_test,pre,pos_label='orange'))


# plt.show()

# print(pre)
# print(df)

# df=sb.get_dataset_names()
# df=sb.load_dataset('diamonds')
# df=pd.read_csv('diamonds.csv')
# x=df[['depth','price']]
# y=df[['cut']]
# x_train,x_test,y_train,y_test=train_test_split(x,y)
# model=DecisionTreeClassifier(criterion='entropy')
# model.fit(x_train,y_train)
# pre=model.predict(x_test)
# ConfusionMatrixDisplay.from_predictions(y_test,pre)
# ascore=accuracy_score(y_test,pre)
# ascore_b=balanced_accuracy_score(y_test,pre)
# print(ascore,ascore_b)
# plt.show()

# print(df)
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sb
# from sklearn.model_selection import train_test_split
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.neighbors import KNeighborsClassifier

# df=pd.read_csv('fruits.csv')
# x=df[['sphericity','weight']]
# y=df['label']
# x_train,x_test,y_train,y_test=train_test_split(x,y,random_state=5)

# model=KNeighborsClassifier(n_neighbors=5)
# model.fit(x_train,y_train)
# pre_prob=model.predict_proba(x_test)
# pre=model.predict(x_test)
# # print(pre_prob[:,0],pre_prob[:,1])

# # df1=pd.DataFrame({'actual':y_test,'predicted':pre,'app_p':pre_prob[:,0],'ora_p':pre_prob[:,1]})
# # print(df1)

# # model=DecisionTreeClassifier()
# # model.fit(x_train,y_train)
# # print(model.predict_proba(x_test))
# # print(model.predict(x_test))


# import pandas as pd 
# import numpy as np 
# import seaborn as sns 
# import matplotlib.pyplot as plt
# from sklearn.model_selection import train_test_split
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.neighbors import KNeighborsClassifier

# df=pd.read_csv('fruits.csv')
# x=df[['sphericity','weight']]
# y=df[['label']]

# x_train,x_test,y_train,y_test=train_test_split(x,y)
# model=KNeighborsClassifier()
# model.fit(x_test,y_test)
# pre_prob=model.predict_proba(x_test)
# print(pre_prob)
# pre=model.predict(x_test)
# print(pre)
# print(pre_prob[:,0],pre_prob[:,1])

# model=DecisionTreeClassifier()
# model.fit(x_train,y_train)
# pre=model.predict_proba(x_test) 
# print(pre)
# print(model.predict(x_test))
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sb
# from sklearn.model_selection import train_test_split
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.neighbors import KNeighborsClassifier

# df=pd.read_csv('fruits.csv')
# x=df[['sphericity','weight']]
# y=df['label']
# x_train,x_test,y_train,y_test=train_test_split(x,y,random_state=5)

# model=KNeighborsClassifier(n_neighbors=5)
# model.fit(x_train,y_train)
# pre_prob=model.predict_proba(x_test)
# pre=model.predict(x_test)
# # print(pre_prob[:,0],pre_prob[:,1])

# # df1=pd.DataFrame({'actual':y_test,'predicted':pre,'app_p':pre_prob[:,0],'ora_p':pre_prob[:,1]})
# # print(df1)

# # model=DecisionTreeClassifier()
# # model.fit(x_train,y_train)
# # print(model.predict_proba(x_test))
# # print(model.predict(x_test))


# import pandas as pd 
# import numpy as np 
# import seaborn as sns 
# import matplotlib.pyplot as plt
# from sklearn.model_selection import train_test_split
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.neighbors import KNeighborsClassifier

# df=pd.read_csv('fruits.csv')
# x=df[['sphericity','weight']]
# y=df[['label']]

# x_train,x_test,y_train,y_test=train_test_split(x,y)
# model=KNeighborsClassifier()
# model.fit(x_test,y_test)
# pre_prob=model.predict_proba(x_test)
# print(pre_prob)
# pre=model.predict(x_test)
# print(pre)
# print(pre_prob[:,0],pre_prob[:,1])

# model=DecisionTreeClassifier()
# model.fit(x_train,y_train)
# pre=model.predict_proba(x_test) 
# print(pre)
# print(model.predict(x_test))
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_curve,auc,RocCurveDisplay

df= pd.read_csv('fruits.csv')

x=  df[['sphericity','weight']]
y= df['label']

x_train,x_test,y_train,y_test=train_test_split(x,y)

# model=DecisionTreeClassifier()
# model1=DecisionTreeClassifier()
# model1.fit(x_train,y_train)
# prob=model1.predict_proba(x_test)
# fpr_t,tpr_t,thres_v_t=roc_curve(y_test,prob[:,0],pos_label='Apple')
# print(auc(fpr_t,tpr_t))

# model=KNeighborsClassifier()
# model.fit(x_train,y_train)
# pred_prob=model.predict_proba(x_test)

# fpr_knn,tpr_knn,thres_v_knn=roc_curve(y_test,pred_prob[:,0],pos_label='Apple')

# print(auc(fpr_knn,tpr_knn))

# RocCurveDisplay.from_estimator(model,x_test,y_test)
# RocCurveDisplay.from_estimator(model1,x_test,y_test)
# plt.show()

# plt.plot(fpr_knn,tpr_knn,marker='*')
# plt.show()
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_curve,auc,RocCurveDisplay

df= pd.read_csv('fruits.csv')

x=  df[['sphericity','weight']]
y= df['label']

x_train,x_test,y_train,y_test=train_test_split(x,y)

# model=DecisionTreeClassifier()
# model1=DecisionTreeClassifier()
# model1.fit(x_train,y_train)
# prob=model1.predict_proba(x_test)
# fpr_t,tpr_t,thres_v_t=roc_curve(y_test,prob[:,0],pos_label='Apple')
# print(auc(fpr_t,tpr_t))

# model=KNeighborsClassifier()
# model.fit(x_train,y_train)
# pred_prob=model.predict_proba(x_test)

# fpr_knn,tpr_knn,thres_v_knn=roc_curve(y_test,pred_prob[:,0],pos_label='Apple')

# print(auc(fpr_knn,tpr_knn))

# RocCurveDisplay.from_estimator(model,x_test,y_test)
# RocCurveDisplay.from_estimator(model1,x_test,y_test)
# plt.show()

# plt.plot(fpr_knn,tpr_knn,marker='*')
# plt.show()