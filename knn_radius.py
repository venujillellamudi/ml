import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder,OrdinalEncoder
from sklearn.neighbors import KNeighborsClassifier,RadiusNeighborsClassifier
from sklearn.preprocessing import minmax_scale
df=sns.load_dataset('iris')
x=df[['petal_length','petal_width']]
y=df['species']
x=pd.DataFrame(minmax_scale(x),columns=x.columns)
x_train,x_test,y_train,y_test=train_test_split(x,y)
model=RadiusNeighborsClassifier(radius=0.05)
model.fit(x_train,y_train)
print(model.predict(x_test))
# print(model.get_params())
# sns.scatterplot(data=x_train[y_train=='setosa'],x='petal_length',y='petal_width',label='setosa')
# sns.scatterplot(data=x_train[y_train=='versicolor'],x='petal_length',y='petal_width',label='versicolor')
# sns.scatterplot(data=x_train[y_train=='virginica'],x='petal_length',y='petal_width',label='virgnica')


# sns.scatterplot(data=x_test,x='petal_length',y='petal_width',label='test_samples')
# plt.legend()
# plt.show()