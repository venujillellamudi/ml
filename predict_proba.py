import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (ConfusionMatrixDisplay,precision_score,
recall_score,f1_score,accuracy_score,balanced_accuracy_score,cohen_kappa_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
df=pd.read_csv('fruits.csv')
x=df[['sphericity','weight']]
y=df['label']
x_train,x_test,y_train,y_test=train_test_split(x,y,random_state=10)
model=KNeighborsClassifier(n_neighbors=5)
model.fit(x_train,y_train)
pre=model.predict(x_test)
print(pre)
pre_pr=model.predict_proba(x_test)
print(pre_pr)
df1=pd.DataFrame({'actual':y_test,'predict':pre,'apple_pro':pre_pr[:,0],'orange_pro':pre_pr[:,1]})
custom_pre=['Apple' if i>0.8 else 'Orange' for i in pre_pr[:,0]]
ConfusionMatrixDisplay.from_predictions(y_test,custom_pre)
plt.show()

# print(custom_pre!=pre)
# print(df1)
print(df1[df1['actual']!=df1['predict']])




#            apples   oranges
# apples      12        5

# oranges     6        15
# 12/12+5
# 12/12+6


# accuracy scvore 12+15/38

# ba;lanced ccuracy score  ((12/17) + (15/21))/2

# cohean kaffa score p(a)-p(e)/1-p(e)

# p(e)=17/38*18/38+21/38*20 /38


           

#             predicted
# acutal         +ve   -ve
#      +ve       tp     fn

#      -ve       fp     tn



# tpr=tp/tp+fn
# fnr= fn/tp+fn
# tpr+fnr=1 
# fnr=1-tpr or sensitivity or recall
 
# fpr=fp/fp+tn
# tnr=tn/tn+fp specificity


# fpr+tnr=1   

# fpr=1-tpr,1-specificity                                  40 -ve  10 +ve

#                                positive    negative
#                 positive        0            10
                
#                 negative        0            40         tpr=0      sensitivity=0   specificity=1
#                                                         fpr=0



#                                 positive    negative
#                 positive        10            0
                
#                 negative        40            0         tpr=1   sensitivity=1
#                                                         fpr=1   specificity=0    




#                              positive    negative

#                 positive        0              10
                   
#                 negative        40            0            tpr=0  sensitive=0    
#                                                            fpr=1  specificity=0   



#                                positive    negative

#                 positive        10            0
                   
#                 negative        0             40          tpr=1       sensitivity=1  
#                                                           fpr=0       specificty=1     



# f1=2*p*r/p+r

# [ 'Apple' if p>=0.5 then 'Orange' for p in pre_po[:,0]]

