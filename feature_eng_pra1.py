import pandas as pd
import numpy as np
from sklearn.preprocessing import OrdinalEncoder
df=pd.DataFrame({'education':['ssc','inter','ug','pg','ug','ssc','inter','pg'],'review':['good','bad','avg','bad','good','avg','good','bad']})
encoder=OrdinalEncoder(categories=[['ssc','inter','ug','pg'],['bad','avg','good']])
df_ord=pd.DataFrame(encoder.fit_transform(df),columns=['edu_ord','review_n'])
print(pd.concat([df,df_ord],axis=1))

# gender_v=np.random.choice(['male','female'],10,replace=True)
# age_v=np.random.choice(range(10,100,3),10,replace=True)
# edu_v=np.random.choice(['ssc','inter','ug','pg'],10,replace=True)
# review_v=np.random.choice(['bad','average','good'],10,replace=True)
# df=pd.DataFrame({'gender':gender_v,'age':age_v,'education':edu_v,'review':review_v})
# df_edu_rev=df.iloc[:,2:]
# endoder=OrdinalEncoder()
# df_edu_rev=pd.DataFrame(endoder.fit_transform(df_edu_rev),columns=['education','review'])
# df.drop(columns=['education','review'],axis=1,inplace=True)
# df['education']=df_edu_rev['education']
# df['review']=df_edu_rev['review']
# df=pd.get_dummies(df,['gender'],drop_first=True,dtype='int8')
# print(df)



