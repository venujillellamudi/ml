import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import ConfusionMatrixDisplay,precision_score,recall_score,f1_score
from sklearn.model_selection import train_test_split
df=pd.read_csv('wisc_bc_data.csv')
x=df.iloc[:,2:]
y=df['diagnosis']
x_train,x_test,y_train,y_test=train_test_split(x,y,random_state=1)
model=DecisionTreeClassifier()
model.fit(x_train,y_train)
pre=model.predict(x_test)
print(precision_score(y_test,pre,pos_label='M'))
print(recall_score(y_test,pre,pos_label='M'))
print(f1_score(y_test,pre,pos_label='M'))
ConfusionMatrixDisplay.from_predictions(y_test,pre)
plt.show()
# print(df)