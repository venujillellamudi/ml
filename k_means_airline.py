import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from kneed import KneeLocator
# a=np.random.randint(1,11,10).reshape(10,1)
# scaler=StandardScaler()
# print(scaler.fit_transform(a))


df=pd.read_csv('airline.csv')
x=df.loc[:,'Seat comfort':'Online boarding']
s_scaler=StandardScaler()
x=pd.DataFrame(s_scaler.fit_transform(x),columns=x.columns)
model=KMeans(n_clusters=4)
model.fit(x)
print(df[model.labels_==0])
# print(model.labels_)
# print(x[model.labels_==0])
# print(np.unique_counts(model.labels_))
# print(model.cluster_centers_)
cen_d=pd.DataFrame(model.cluster_centers_,columns=x.columns)
# print(cen_d)
# print(model.cluster_centers_)
# plt.bar(x.columns,model.cluster_centers_[0])
# plt.xticks(rotation=90)
# plt.show()






# inertia=[]
# for i in range(1,11):
#     model=KMeans(i)
#     model.fit(x)
#     inertia.append(model.inertia_)
# kmee=KneeLocator(range(1,11),inertia,curve='convex',direction='decreasing')
# print(kmee.elbow)
# plt.plot(range(1,11),inertia,marker='*')
# plt.show()
# print(x)
# print(df.columns)


