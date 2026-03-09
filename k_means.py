import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from kneed import KneeLocator
from sklearn.metrics import silhouette_score
from sklearn.datasets import load_iris,make_blobs
df=pd.read_csv('fruits.csv')
x=df[['sphericity','weight']] 
model=KMeans(n_clusters=2)
model.fit(x)
# print(model.inertia_)
# print(model.score(x))
# print(silhouette_score(x,model.labels_))
inertia=[]
for i in range(1,11):
    model=KMeans(n_clusters=i)
    model.fit(x)
    # print(model.inertia_)
    inertia.append(model.inertia_)

knee=KneeLocator(range(1,11),inertia,curve='convex',direction='decreasing')
print(knee.elbow)
plt.plot(range(1,11),inertia,marker='*')
plt.show()
# # print(model.inertia_)
# print(model.score(x))
# print(model.labels_)
# print(model.predict(x))
# print(df[model.labels_==0])
# print(model.n_iter_)
# print(model.cluster_centers_)
# print(x[model.labels_==0].mean())
# centroids=model.cluster_centers_
# a=np.sum((x[model.labels_==0].sphericity-centroids[0,0])**2)
# b=np.sum((x[model.labels_==0].weight-centroids[0,1])**2)
# c=np.sum((x[model.labels_==1].sphericity-centroids[1,0])**2)
# d=np.sum((x[model.labels_==1].weight-centroids[1,1])**2)
# print(a+b+c+d)
# cal=((centroids[0,0]-x[model.labels_==0]['sphericity'])**2)+((centroids[0,1]-x[model.labels_==0]['weight'])**2).sum()
# cal1=((centroids[1,0]-x[model.labels_==1]['sphericity'])**2)+((centroids[1,1]-x[model.labels_==1]['weight'])**2).sum()
# print(cal+cal1)
# plt.scatter(data=x[model.labels_==0],x='sphericity',y='weight',label='cluster_0')
# plt.scatter(data=x[model.labels_==1],x='sphericity',y='weight',label='cluster_1')
# plt.scatter(x=centroids[:,0],y=centroids[:,1])
# plt.scatter(data=x[model.labels_==2],x='sphericity',y='weight',label='cluster_2')
# plt.legend()
# plt.show()
# plt.savefig('clusters.jpeg')

#################
# sklearn also datasets like seaborn 
# df=load_iris()
# print(type(df))#<class 'sklearn.utils._bunch.Bunch'>
# print(df.keys())#dict_keys(['data', 'target', 'frame', 'target_names', 'DESCR', 'feature_names', 'filename', 'data_module'])
# print(df['data'])#features
# print(df['target'])#target continous
# print(df['target_names'])
# iris=pd.DataFrame(data=df['data'],columns=['c1','c2','c3','c4'])
# iris['target']=df['target']
# print(iris)

#make blob

# features,target=make_blobs(300,2,centers=3,random_state=5)
# df=pd.DataFrame(features,columns=['c1','c2'])
# df['target']=target
# model=KMeans(n_clusters=3)
# model.fit(df)
# print(silhouette_score(df,model.labels_))
# print(model.cluster_centers_)
# print(model.n_features_in_)
# print(model.inertia_)

# plt.scatter(data=df[target==0],x='c1',y='c2')
# plt.scatter(data=df[target==1],x='c1',y='c2')
# plt.scatter(data=df[target==2],x='c1',y='c2')
# plt.show()
# df=load_iris()
# print(df['data'],df['feature_names'],df['target'],df['target_names'])

