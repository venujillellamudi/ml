import numpy as np
import matplotlib.pyplot as plt

# im=img.copy()
# print(im.resize(30,30))
# plt.imshow(im)
# plt.show()
# img=plt.imread('roger.jpg')
# imgs=img.copy()
# imgs[8:60,64]=[255,0,0]
# imgs[8,64:107]=[255,255,255]
# imgs[60,64:107]=[0,0,0]
# imgs[8:59,107]=[255,0,0]


# plt.imshow(imgs)
# plt.show()

# img=plt.imread('sports.jpg')

# gray_f_c=img[:,:,2]

# plt.imshow(gray_f_c,cmap='gray')
# plt.show()

# img=plt.imread('cat_gray.jpg')

# img1=img[:,:,0]

# print(img1.shape)

# plt.imshow(img1,cmap='gray')
# plt.show()

# print(img)
# plt.imshow(img)
# plt.show()

# img=plt.imread('sports.jpg')
# imgs=img.copy()
# imgs[:,:,1]=0
# imgs[:,:,2]=0
# plt.imshow(imgs)
# plt.show()

# img=plt.imread("roger.jpg")
# face=img[8:61,67:102]
# print(face.shape)
# plt.imshow(face)
# plt.show()

# imgt=img.copy()

# imgt[:,:,:]=[255,0,0]

# imgt[0,0,0]=255
# imgt[0,0,1]=255
# imgt[0,0,2]=255

# plt.imshow(img)
# plt.show()

# print(type(img),img.shape)
# plt.imshow(img)
# plt.show()
#second class
import numpy as np
import cv2
import matplotlib.pyplot as plt

img=cv2.imread('roger.jpg')
img_g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
img_gf=img_g.flatten()
img_gf=cv2.resize(img_gf,(192,204))
plt.imshow(img_gf,cmap='gray')
plt.show()
# plt.imshow(img_f)
# plt.show()
# img=cv2.imread('nature.jpg')
# plt.imshow(img)
# plt.show()


# img_t=cv2.putText(img,'roger',(50,50),3,1,255,1)
# plt.imshow(img_t)
# plt.show()

# img_c=cv2.circle(img,(50,50),30,[255,0,0],1)
# plt.imshow(img_c)
# plt.show()
# img_g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
# img_g=cv2.cvtColor(img_g,cv2.COLOR_GRAY2BGR)
# plt.imshow(img_g)
# plt.show()
# plt.imshow(img_g,cmap='gray')
# plt.show()

# plt.imshow(img)
# plt.show()