import numpy as np
import matplotlib.pyplot as plt

# img=plt.imread('roger.jpg')
# print(img)
# print(img.shape)
# print(img)
# img_s=img[:,:,1]
# print(img_s)
# plt.imshow(img_s)
# plt.show()
# imgs=img.copy()
# imgs[30:500,750]=[255,0,0]
# imgs[30:500,1130]=[255,0,0]
# imgs[25,750:1130]=[255,0,0]
# imgs[497,750:1130]=[255,0,0]
# plt.imshow(imgs)
# plt.show()
img=plt.imread('roger.jpg')
imgs=img.copy()
imgs[:,:,0]=0
imgs[:,:,1]=0
# imgs[:,:,2]=0
plt.imshow(imgs)
plt.show()