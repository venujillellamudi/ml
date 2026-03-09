import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import minmax_scale
df=pd.read_csv('fruits.csv')
x=df[['sphericity','weight']]
df=pd.DataFrame(minmax_scale(x),columns=x.columns)
print(df)
# print(x)
# print(df)
# model=KMeans(n_clusters=2)
# model.fit(df)
# pre=model.predict(df)
# cc=model.cluster_centers_
# print(cc)
# print(cc[0:2,0])
# print(cc[0:2,1])
# print(pre)
# inertia=[]
# for i in range(1,11):
#     model=KMeans(n_clusters=i)
#     model.fit(df)
#     c=model.inertia_
#     inertia.append(c)
# print(inertia)  
# plt.scatter('sphericity','weight',data=df[pre==1]) 
# plt.scatter('sphericity','weight',data=df[pre==0])
# plt.scatter(cc[0:2,0],cc[0:2,1])
# plt.show()   