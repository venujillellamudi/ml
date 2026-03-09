import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import ConfusionMatrixDisplay,r2_score
from sklearn.preprocessing import LabelEncoder,OrdinalEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LinearRegression 
df=pd.DataFrame({'distance':[1,2,3,4,5,6,7,8,9,10],'price':np.random.randint(101,size=10)})
model=LinearRegression()
model.fit(df[['distance']],df['price'])
print(model.score(df[['distance']],df['price']))
# print(model.predict(df[['distance']]))
# print(model.coef_,model.intercept_)
predicted_values=model.coef_*df['distance']+model.intercept_
# plt.scatter(x='distance',y='price',data=df)
# plt.scatter(x=df.distance,y=pedicted_values)
# plt.show()
sse=np.sum((df['price']-predicted_values)**2)
ssen=np.sum((df['price']-df['price'].mean())**2)
print(1-sse/ssen)
print(r2_score(df['price'],predicted_values))