import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import ConfusionMatrixDisplay,r2_score
from sklearn.preprocessing import LabelEncoder,OrdinalEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LinearRegression,LogisticRegression


# for i in range(25):
#     x=np.random.randint(1,101)
#     y=np.exp(x)/(1+np.exp(x))
#     print(x,y)
# x=np.arange(1,101)
# y=2*x+5
# y_s=np.exp(y)/(1+np.exp(y))
# plt.scatter(y,y_s)
# plt.show()
# df=pd.read_csv('sepsis.csv')
# df.columns=[c.lower() for c in df.columns]
# x=df.iloc[:,:5]
# y=df['death']
# model=LogisticRegression()
# model.fit(x,y)
# # print(model.coef_,model.intercept_)
# coef=model.coef_[0]
# intercept=model.intercept_[0]

# l_all=[]
# for i in range(15,91):
#     lin_eval=1*coef[0]+1*coef[1]+1*coef[2]+i*coef[3]+1*coef[4]+intercept
#     sig_cal=np.exp(lin_eval)/(1+np.exp(lin_eval))
#     l_all.append(sig_cal)

# l_si=[]
# for i in range(15,91):
#     lin_eval=1*coef[0]+0*coef[1]+0*coef[2]+i*coef[3]+1*coef[4]+intercept
#     sig_cal=np.exp(lin_eval)/(1+np.exp(lin_eval))
#     l_si.append(sig_cal)

# l_ma=[]
# for i in range(15,91):
#     lin_eval=0*coef[0]+1*coef[1]+1*coef[2]+i*coef[3]+0*coef[4]+intercept
#     sig_cal=np.exp(lin_eval)/(1+np.exp(lin_eval))
#     l_ma.append(sig_cal)

# plt.plot(range(15,91),l_all,label='s-1,i-1,a-1,m-1')
# plt.plot(range(15,91),l_si,label='s-1,i-1,a-0,m-0')
# plt.plot(range(15,91),l_ma,label='s-0,i-0,a-1,m-1')
# plt.plot([15,90],[0.5,0.5])
# plt.legend()
# plt.show()

# reg=np.dot(x,coef)+intercept
# reg_s=np.exp(reg)/(1+np.exp(reg))
# print(model.predict_proba(x))
# print(model.predict(x))
# pre=model.predict_proba(x)
# pre_c=[0 if i>=0.5 else 1 for i in pre[:,0]]
# print(pre_c)

# plt.scatter(reg,reg_s)
# plt.show()
# print(np.dot(x,coef)+intercept)
# print((x*coef).sum(axis=1)+intercept)
# print(model.predict(x))
# print(model.score(x,y))
# ConfusionMatrixDisplay.from_estimator(model,x,y)
# plt.show()
# x=np.array([[1,2,3],[1,2,3],[1,2,3]])
# y=np.array([2,4,6])
# print((x*y).sum(axis=1)+10)
# print(np.dot(x,y))
# x=np.arange(1,101)
# y=(2*x)+2

# plt.scatter(y,y_s)
# plt.show()
# print(y_s)
# plt.scatter(x,y)
# plt.show()