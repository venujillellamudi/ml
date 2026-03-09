# * *  * *

#  *  * *  * * * 

#    *  * *


#   *  * * *
#     *  * 
# 1/4+1/4+1/4  1/2+1/3
# 1/3+1/4  1/2                4   2  1/4  1/2

# x1-x2+

# *   * 

# x1-x2+y1-y2+z1-z2


# distance call                      *

#                              *     *                          Euclidian distance    absolute distance manhatten distance

# p=2  p=1

# weight=uniform  distance

# 1/4+1/4+1/4  1/2+1/2


# 4   2

#   *
# 1/4  1/2


# color
# red
# green
# blue

#          0
#          1
#          2


#               height  weight
#                5.6     70
#                6.2     90
#                5.5     50                      *

#                                                *         
# min_max_scale

# 69.99
# 71

# 1
# 2
# 3
# 4
# 5       0   to  1


# 1-1/5-1  2-1/5-1  3-1/5-1  4-1/5-1  5-1/5-1
#  0        0.25    0.5      0.75     1


import numpy as np 
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import minmax_scale
from sklearn.metrics import ConfusionMatrixDisplay
df=pd.read_csv('apples_and_oranges.csv')
# print(df.info())
# res=minmax_scale(df[['Size','Weight']])
# x=pd.DataFrame(res,columns=['Size','Weight'])
# y=df['Class']
# print(res)
# x=df[['Weight','Size']]
# y=df['Class']
# x_train,x_test,y_train,y_test=train_test_split(x,y,random_state=5)
model=KNeighborsClassifier()
# model.fit(x_train,y_train)
# print(model.score(x_train,y_train))
# print(model.score(x_test,y_test))
# ConfusionMatrixDisplay.from_estimator(model,x_test,y_test)
# pre=model.predict(x_test)
# plt.show()


#  data visualization
# print(pre)
# plt.scatter('Size','Weight',data=x_train[y_train=='apple'] ,label='t_apple')
# plt.scatter('Size','Weight',data=x_train[y_train=='orange'], label='t_orange')
# # plt.scatter('Size','Weight' ,data=x_test ,label="test")
# plt.scatter('Size','Weight',data=x_test[y_test==pre],label='right')
# plt.scatter('Size','Weight',data=x_test[y_test!=pre],label='wrong')

# plt.legend()
# ConfusionMatrixDisplay.from_estimator(model,x_test,y_test)
# plt.show()

# sns.scatterplot(data=x_train,x='Size',y="Weight",hue=y_train['Class'])
# plt.show()