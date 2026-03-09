import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns  
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
df=pd.read_csv('weight-height.csv')
df=pd.get_dummies(data=df,columns=['Gender'],dtype='int16')
# print(df)
model=LinearRegression()
model.fit(df[['Height','Gender_Male','Gender_Female']],df['Weight'])
print(model.coef_,model.intercept_)
# pre=model.predict(df[['Height','Gender_Female']])

# print(r2_score(df['Weight'],pre))
# print(model.score(df[['Height']],df['Weight']))
# plt.scatter('Height','Weight',data=df[df['Gender_Female']==1],label='female')
# plt.scatter('Height','Weight',data=df[df['Gender_Female']==0],label='male')
# plt.scatter(df['Height'],pre)
# plt.legend()
# plt.show()




# df=pd.DataFrame({'distance':[1,2,3,4,5],'price':[12,17,14,20,18]})
# model=LinearRegression()
# model.fit(df[['distance']],df['price'])
# print(model.coef_,model.intercept_)
# pre=model.predict(df[['distance']])
# print(np.sum((df['price']-pre)**2))
# print(np.sum((df['price']-np.mean(df['price']))**2))

# print(1-np.sum((df['price']-pre)*2)/np.sum((df['price']-np.mean(df['price']))*2))
# print(model.score(df[['distance']],df['price']))
# print(r2_score(df['price'],pre))




# print(pre)
# print(np.sum(df['price']-pre))
# print(model.score(df[['distance']],df['price']))

# plt.scatter('distance','price',data=df)
# plt.plot(df['distance'],pre,marker='o' ,color='green')

# plt.show()