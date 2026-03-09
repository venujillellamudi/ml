import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import minmax_scale
from sklearn.cluster import KMeans
from kneed import KneeLocator

df=pd.read_csv('fruits.csv')

x=df[['sphericity','weight']]

df=pd.DataFrame(minmax_scale(x),columns=x.columns)

model=KMeans(n_clusters=3)
model.fit(df)
cc=model.cluster_centers_
cluster=model.labels_

cc=pd.DataFrame(cc)
# print(cc.iloc[:,0])
# print(cc.iloc[:,1])

# plt.scatter(x='sphericity',y='weight',data=df[cluster==0])
# plt.scatter(x='sphericity',y='weight',data=df[cluster==1])
# plt.scatter(x='sphericity',y='weight',data=df[cluster==2])
# plt.scatter(cc.iloc[:,0],cc.iloc[:,1])
# plt.scatter([cc[0][0]],[cc[0][1]])
# plt.scatter([cc[1][0]],[cc[1][1]])
# plt.scatter([cc[2][0]],[cc[2][1]])
# plt.show()


# print(cc[0][0],cc[0][1])
# print(cc[1][0],cc[1][1])
# print(cc[2][0],cc[2][1])



# inertia=[]
# for c in range(1,11):
#     model=KMeans(n_clusters=c)
#     model.fit(x)
#     inertia.append(model.inertia_)
    

# knee=KneeLocator(range(1,11),inertia,curve='convex',direction='decreasing')
# print(knee.elbow)

# plt.plot(range(1,11),inertia,marker='*')
# plt.show()
    
# model=KMeans(n_clusters=1)
# model.fit(df)
# v1=np.sum((np.mean(df.sphericity)-df.sphericity)**2)
# v2=np.sum((np.mean(df.weight)-df.weight)**2)
# print(model.inertia_)
# print(v1+v2)
# print(model.n_iter_)
# print(model.labels_)
# clusters=model.predict(df)
# df0=df[clusters==0]
# df1=df[clusters==1]
# cc=model.cluster_centers_
# print(cc[:][0],cc[:][1])
# print(cc)
# print(np.mean(df0.sphericity),np.mean(df1.sphericity))

# plt.scatter(df0.sphericity,df0.weight,color='red')
# plt.scatter(df1.sphericity,df1.weight,color='green')
# plt.scatter([np.mean(df0.sphericity)],[np.mean(df0.weight)])
# plt.scatter(cc[:][0],cc[:][1])

# plt.show()
26/12/2025

# import pandas as pd 
# import numpy as np  
# import matplotlib.pyplot as plt

# from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
# from kneed import KneeLocator

# d=[5,10,13,8,6,12,11]
# res=(d-np.mean(d))/np.std(d)
# print(res)
# print(np.mean(d))
# print(np.mean(res),np.std(res))

scaling=StandardScaler()

sou=pd.read_csv('airline.csv')
df=pd.read_csv('airline.csv')

df=df.loc[:,'Seat comfort':'Online boarding']

df=pd.DataFrame(scaling.fit_transform(df),columns=df.columns)


model=KMeans(n_clusters=4)
model.fit(df)
clusters=model.labels_
cc=model.cluster_centers_


df_c=pd.DataFrame(cc,columns=df.columns)

df0=sou[clusters==0]
df1=sou[clusters==1]
df2=sou[clusters==2]
df3=sou[clusters==3]

print(df0.groupby(['Gender','satisfaction']).size())

# print(df0.head(100))
# print(np.unique(clusters,return_counts=True))



# print(df_c.head(5))

# plt.bar(df_c.columns,df_c.iloc[0])
# plt.show()
# print(cc)

# inertia=[]
# for i in range(1,11):
#     model=KMeans(n_clusters=i)
#     model.fit(df)
#     inertia.append(model.inertia_)

# locator=KneeLocator(range(1,11),inertia,curve='convex',direction='decreasing')
# print(locator.elbow)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sb

from sklearn.cluster import KMeans
from sklearn.datasets import load_iris,make_blobs
from sklearn.metrics import silhouette_score
from kneed import  KneeLocator
# df=sb.load_dataset('iris')

# iris=load_iris()
# print(iris['data'])
# print(iris['target'])
# print(iris['feature_names'])

# df,clu=make_blobs(n_samples=300,n_features=2,centers=3,random_state=5)

df,clu=make_blobs(n_samples=30000,n_features=2,centers=2,random_state=6)

# model=KMeans(n_clusters=8,max_iter=5)
# model.fit(df)
# print(model.n_iter_)

# model=KMeans(n_clusters=2,init='random',n_init=1)
# model.fit(df)
# cc=model.cluster_centers_
# print(model.n_iter_)




plt.scatter(df[clu==0][:,0],df[clu==0][:,1])
plt.scatter(df[clu==1][:,0],df[clu==1][:,1])
plt.scatter(cc[:,0],cc[:,1])
# plt.scatter(df[clu==2][:,0],df[clu==2][:,1])
plt.show()

# model=KMeans(n_clusters=2)
# model.fit(df)
# clu=model.labels_
# print(silhouette_score(df,clu))

# inertia=[]
# for i in range(1,6):
#     model=KMeans(n_clusters=i)
#     model.fit(df)
#     inertia.append(model.inertia_)

# locator=KneeLocator(range(1,6),inertia,curve='convex',direction='decreasing')
# print(locator.elbow)