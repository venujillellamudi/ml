import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns  
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score,accuracy_score
# df =pd.read_csv('weight-height.csv')
# # print(df.info())
# model=LinearRegression()
# model.fit(df[['Height']],df[['Weight']])
# pre=model.predict(df[['Height']])
# print(model.score(df[['Height']],df[['Weight']]))
# print(r2_score(df['Weight'],pre))
# print(model.coef_,model.intercept_)
# plt.scatter('Height','Weight',data=df[['Weight','Height']],label='train')
# plt.scatter(df['Height'],pre,label='test')
# plt.legend()
# plt.show()
# model=LinearRegression()
# model.fit(df[['Weight']],df[['Height']])
# pre=model.predict(df[['Weight']])
# print(model.score(df[['Weight']],df[['Height']]))
# print(r2_score(df['Height'],pre))
# plt.scatter('Height','Weight',data=df[['Weight','Height']])
# plt.show()[]
# df=pd.DataFrame({'distance':[1,2,3,4,5],'prices':[12,15,17,9,22]})
# model=LinearRegression()
# model.fit(df[['distance']],df[['prices']])
# print(model.score(df[['distance']],df[['prices']]))
# pre=model.predict(df[['distance']])
# print(pre)
# print(np.sum(df[['prices']]-pre))
# plt.plot(df['distance'],df[['prices']])
# plt.plot(df[['distance']],pre)
# plt.show()
#coefficient of determination
# print(np.sum((df[['prices']]-pre)**2))
# print(np.sum((df[['prices']]-np.mean(df[['prices']]))**2))
# print(1-(np.sum((df[['prices']]-pre)**2)/np.sum((df[['prices']]-np.mean(df[['prices']]))**2)))
# print(r2_score(df[['prices']],pre))
# print(model.score(df[['distance']],df[['prices']]))

### insurance 

# df=pd.read_csv('insurance.csv')
# print(df)
# print(df.info())
# model=LinearRegression()
# model.fit(df[['age']],df[['expenses']])
# pre=model.predict(df[['age']])
# print(model.score(df[['age']],df[['expenses']]))
# print(r2_score(df[['expenses']],pre))
# model.fit(df[['bmi']],df[['expenses']])
# pre=model.predict(df[['bmi']])
# print(model.score(df[['bmi']],df[['expenses']]))
# print(r2_score(df[['expenses']],pre))
# df=pd.get_dummies(df,columns=['smoker'],dtype='int32',)
# print(df)
# model.fit(df[['smoker_yes']],df[['expenses']])
# pre=model.predict(df[['smoker_yes']])
# print(model.score(df[['smoker_yes']],df[['expenses']]))
# print(r2_score(df[['expenses']],pre))
# df=pd.get_dummies(df,columns=['smoker'],dtype='int32',drop_first=True)
# df=pd.get_dummies(df,columns=['smoker'],dtype='int32',drop_last=True)
# df=pd.get_dummies(df,columns=['smoker'],dtype='int32',)
# print(df)
# model.fit(df[['smoker_yes','bmi','age']],df[['expenses']])
# pre=model.predict(df[['smoker_yes','bmi','age']])
# print(model.score(df[['smoker_yes','bmi','age']],df[['expenses']]))
# print(r2_score(df[['expenses']],pre))
# print(model.coef_)
# df=pd.get_dummies(df,columns=['smoker'],dtype='int32',)
# print(df)
# # df['bmi30']=df['bmi'].apply(lambda x: 1 if x > 30 else 0)
# df['bmi30'] = df.apply(lambda x: 1 if x[2]>=30 else 0,1)
# print(df)
# model.fit(df[['smoker_yes','bmi30']],df[['expenses']])
# pre=model.predict(df[['smoker_yes','bmi30']])
# print(model.score(df[['smoker_yes','bmi30']],df[['expenses']]))
# print(r2_score(df[['expenses']],pre))
# print(model.coef_)
# df=pd.get_dummies(df,columns=['smoker'],dtype='int32',)
# print(df)
# df['bmi30']=df['bmi'].apply(lambda x: 1 if x > 30 else 0)
# df['bmi30'] = df.apply(lambda x: 1 if x[2]>=30 else 0,1)
# df['smokerbmi30']=df.apply(lambda x:1 if (x[2]>=30) & x[7]==1 else 0 ,1)
# print(df)
# model.fit(df[['smoker_yes','smokerbmi30','age']],df[['expenses']])
# pre=model.predict(df[['smoker_yes','smokerbmi30','age']])
# print(model.score(df[['smoker_yes','smokerbmi30','age']],df[['expenses']]))
# print(r2_score(df[['expenses']],pre))
# print(model.coef_)
import pandas as pd
import numpy as np

# Create dataframe
# df = pd.DataFrame({
#     'col1': np.random.randint(1, 51, 10),
#     'col2': np.random.randint(1, 51, 10),
#     'col3': np.random.randint(1, 51, 10)
# })

# print(df)

# print(df)
# df['bmi30'] = df.apply(lambda x: print(pd.DataFrame(x),x[0]*100),)
# print(df)
# import pandas as pd

# df = pd.DataFrame({
#     'dept': ['A','A','A','B','B','B'],
#     'salary': [100, 200, 150, 300, 250, 400],
#     'age': [25, 30, 35, 40, 45, 50]
# })
# result = df.groupby('dept').apply(
#     lambda g: pd.Series({
#         'mean_salary': g['salary'].mean(),
#         'max_age': g['age'].max()
#     })
# )

# print(result)
# def center_salary(group):
#     group['salary_centered'] = group['salary'] - group['salary'].mean()
#     return group

# result = df.groupby('dept').apply(center_salary)
# print(result)
# se=pd.Series([1,2,3,4,5])
# print(type(se.index))


