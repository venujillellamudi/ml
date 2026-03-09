import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder,OrdinalEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import minmax_scale
df=sns.load_dataset('iris')
x=df[['petal_length','petal_width']]
y=df['species']
x=pd.DataFrame(minmax_scale(x),columns=x.columns)
x_train,x_test,y_train,y_test=train_test_split(x,y)
model=KNeighborsClassifier()
model.fit(x_train,y_train)
print(model.score(x_test,y_test))

# # print(df)
# sns.pairplot(df,hue='species')
# plt.show()