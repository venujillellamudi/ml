import pandas as pd
import numpy as np
import seaborn as sb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression,LinearRegression
from sklearn.metrics import ConfusionMatrixDisplay


# x=np.linspace(-5,5,100)
# y=np.linspace(1,6,3)
# print(y)
# print(x)
# y=5*x+10
# print(y)
# s=np.exp(y)/(1+np.exp(y))

# plt.plot(y,s)
# plt.show()

# plt.scatter(x,y)
# plt.show()

# df=pd.read_csv('sepsis.csv')
# x=df[['Shock',"Malnutrition",'Alcoholism','Age','Infection']]
# y=df.Death
# print(df.columns)

# model=LogisticRegression()
# model.fit(x,y)
# w,b=model.coef_[0],model.intercept_[0]
# print(w,b)
# print(type(w))
# print(w.ndim)

# y_v=x.dot(w)+b
# print(y_v)
# print(model.predict(x))
# p=np.exp(y_v)/(1+np.exp(y_v))
# print(p.head(50))
# print(model.predict(x))
# print(model.predict_proba(x))
# prob=model.predict_proba(x)[:,1]   0     1
# print(prob)                        0.95  0.05  0
# p1=[]                              
# for i in range(17,95):
#     y_v=1*w[0]+1*w[1]+1*w[2]+i*w[3]+1*w[4]+b
#     s=np.exp(y_v)/(1+np.exp(y_v))
#     p1.append(s)

# p2=[]
# for i in range(17,95):
#     y_v=0*w[0]+0*w[1]+0*w[2]+i*w[3]+0*w[4]+b
#     s=np.exp(y_v)/(1+np.exp(y_v))
#     p2.append(s)
    
# p3=[]
# for i in range(17,95):
#     y_v=0*w[0]+0*w[1]+1*w[2]+i*w[3]+1*w[4]+b
#     s=np.exp(y_v)/(1+np.exp(y_v))
#     p3.append(s)
    
# p4=[]
# for i in range(17,95):
#     y_v=1*w[0]+1*w[1]+0*w[2]+i*w[3]+0*w[4]+b
#     s=np.exp(y_v)/(1+np.exp(y_v))
#     p4.append(s)
    
# p5=[]
# for i in range(17,95):
#     y_v=1*w[0]+0*w[1]+1*w[2]+i*w[3]+0*w[4]+b
#     s=np.exp(y_v)/(1+np.exp(y_v))
#     p5.append(s)
    
# plt.plot(range(17,95),p1,label='s=y,m=y,a=y,i=y')
# plt.plot(range(17,95),p2,label='s=n,m=n,a=n,i=n')
# plt.plot(range(17,95),p3,label='s=n,m=n,a=y,i=y')
# plt.plot(range(17,95),p4,label='s=y,m=y,a=n,i=n')
# plt.plot(range(17,95),p5,label='s=y,m=n,a=y,i=n')
# plt.plot(range(1,95),[0.5]*94)
# plt.legend()
# plt.show()
    

# print(df.describe()['Age'])

# model=LogisticRegression()
# x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.1)
# model.fit(x_train,y_train)
# pre=model.predict(x_test)
# ConfusionMatrixDisplay.from_predictions(y_test,pre)
# plt.show()
# print(model.predict_proba(x))
# print(model.predict(x))
# coef=model.coef_[0]
# int=model.intercept_[0]
# y_v=x.dot(coef)+int
# print(model.score(x,y))
# ConfusionMatrixDisplay.from_estimator(model,x,y)
# plt.show()



# print(model.predict(x))
# print()
# print(np.array(y))
# print(coef,int)
# print(y_v)

# s=np.exp(y_v)/1+np.exp(y_v)

# print(s.head(50))
# plt.plot(y_v,s)
# plt.show()
# print(s)

# print(x['Shock']*1.6972+x['Malnutrition']*0.6838+x['Alcoholism']*1.6552+x['Age']*0.0603+x['Infection']*1.2588+int)


# import seaborn as sb
# df=sb.load_dataset('iris')
# x=df[['petal_length','petal_width']]
# y=df.species
# x_train,x_test,y_train,y_test=train_test_split(x,y)
# model=LogisticRegression()
# model.fit(x_train,y_train)
# w,b=model.coef_[0],model.intercept_[0]
# y_v=x.dot(w)+b
# s=np.exp(y_v)/(1+np.exp(y_v))
# print(s)
# ConfusionMatrixDisplay.from_estimator(model,x_train,y_train)
# plt.show()
# print(model.predict_proba(x_test)

df=pd.read_csv('sepsis.csv')
x=df[['Shock','Malnutrition','Alcoholism','Age','Infection']]
y=df['Death']
# print(df.columns)
model=LogisticRegression()
model.fit(x,y)
w,b=model.coef_[0],model .intercept_[0]
# print(w,b)
z=x.dot(w)+b
p=np.exp(z)/(1+np.exp(z))
# print(p.head(50))
# print(model.predict(x))
# print(model.predict_proba(x))


# p1=[]
# for i in range(17,95):
#     z=0*w[0]+0*w[1]+0*w[2]+0*w[3]+0*w[4]+b
#     p=np.exp(z)/((np.exp(z)))
#     p1.append(p)

# p2=[]
# for i in range(17,95):
#     z=0*w[0]+0*w[1]+0*w[2]+0*w[3]+i*w[4]+b
#     p=np.exp(z)/((np.exp(z)))
#     p2.append(p)
    
# plt.plot(range(17,95),p1,label='s=y,m=y,a=n,i=n')
# plt.plot(range(17,95),p2,label='s=n,m=n,a=y,i=n')
# plt.show()