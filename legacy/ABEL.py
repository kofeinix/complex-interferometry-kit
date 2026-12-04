# -*- coding: utf-8 -*-
"""
Created on Wed May 30 00:33:43 2018

@author: Vladimir
"""

# -*- coding: utf-8 -*-
"""
Created on Sat May 19 21:02:20 2018

@author: Кочетков Юрий
"""
from math import sqrt, exp, pi
import numpy as np
import matplotlib.pyplot as plt 
import matplotlib.cm as cm 
import matplotlib.axes as ax
x, y, z = np.loadtxt('K:\\Work\\PALS\\TEST\\test512_005.dat', unpack=True)
N=512

print('Imported! Processing...')
image=np.zeros((N,N))
result=np.zeros((N,N))
xline=x[0:N]
yline=y[0:N**2:N]

print('Plotting image...')

m=0
for i in range(0,N,1):
    for k in range(0,N,1):
        image[i,k]=z[m]
        m=m+1
        
print('Input image!')     
 
plt.imshow(np.array(z).reshape(512,512),cmap=cm.hot)
plt.colorbar()
plt.savefig('K:\\Work\\PALS\\TEST\\test512_005.png',dpi=300,bbox_inches='tight') 
plt.show()
"""      
plt.plot(yline[int(N/2):N:1],image[int(N/2):N:1,1])
plt.plot(xline,image[256,:])
"""
print('Performing Abel transformation...')

for qwe in range(0,N,1):
    S=image[int(N/2):N:1,qwe]
    f = [None] *(int(N/2))
    for i in range (int(N/2)-1,-1,-1):    
        summa=0
        for k in range (i+1,int(N/2),1):
            summa=summa+2*(sqrt((1+k)**2-(i)**2)-sqrt(k**2-(i)**2))*f[k]
        f[i]=(1/(2*(sqrt((i+1)**2-(i)**2)-sqrt((i)**2-(i)**2))))*(N*S[i]-summa)
    result[int(N/2):N:1,qwe]=f
    result[0:int(N/2):1,qwe]=f[::-1]
    
print('Transformed image!')  
plt.imshow(np.array(result).reshape(512,512),extent=[min(x),max(x),min(y),max(y)],cmap=cm.hot)
plt.colorbar()
plt.savefig('D://result.png',dpi=300,bbox_inches='tight')
print('Image saved!')  
print('------------')  

print('Saving dat file... Warning - input file override. If you want to use inputs - launch code again')
for i in range(0,N,1):
    for k in range (0, N,1):
        z[k]=result[i,k]
 
out=np.zeros((N**2,3))
out[:,0]=x.transpose()
out[:,1]=y.transpose()
out[:,2]=z.transpose()
np.savetxt('D://result.dat', out)
print('Dat file saved!')

