import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.neighbors import RadiusNeighborsClassifier
from sklearn.model_selection import train_test_split
df=pd.read_csv('apples_and_oranges.csv')
# print(df.info())
df.columns=[c.lower() for c in df.columns]
x_train,x_test,y_train,y_test=train_test_split(df[['weight','size']],df['class'])
model=RadiusNeighborsClassifier(radius=2)
model.fit(x_train,y_train)
pre=model.predict(x_test)
print(model.score(x_train,y_train))
print(model.score(x_test,y_test))
plt.scatter('weight','size',data=df[['weight','size']],label='train')
plt.scatter('weight','size',data=x_test,label='test')
plt.legend()
plt.show()
