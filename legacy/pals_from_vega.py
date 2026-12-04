# -*- coding: utf-8 -*-
"""
Created on Fri Sep 24 21:22:05 2021

@author: Юрий
"""
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
import numpy as np
import Post_IDEA as PI
import statistics
import matplotlib.pyplot as plt 
import matplotlib.cm as cm 
import matplotlib.axes as ax
import cv2
import random
import My_Colormaps
import statistics
from subprocess import Popen
import subprocess
import os, shutil 
import ABEL1 as A1
from math import sqrt, pi, log, cos, sin, exp, factorial
import scipy.special as spec
def run_batch_file(file_path):
    p1=Popen(file_path,creationflags=subprocess.CREATE_NEW_CONSOLE)
    p1.wait()
    
def save(xx,yy,zz, array, pathto, name, step1=1024):
    
    NN, NN1 = np.shape(array)
    if NN!=1024 or NN1!=1024:
        NN=NN1=(sqrt(len(zz)))
        if not NN.is_integer():
            NN=step1
            NN1=int(len(zz)/step1)
    elif (sqrt(len(zz)))!=1024:
        difference=1024*1024-len(zz)
        zz=np.append(zz, np.zeros((1,int(difference/2))))
        zz=np.append(np.zeros((1,int(difference/2))), zz)
        xx=np.append(xx,xx[0:1024])
        yy=np.append(yy, (abs(yy[1024]-yy[0])+yy[-1])*np.ones((1,1024)))
                
    print('Saving dat file... Warning - input file override. If you want to use inputs - launch code again')
    znew=np.zeros_like(zz)
    m=0
    for i in range(0,NN1,1):
        for k in range (0, NN,1):
            znew[m]=(array)[i,k]
            m=m+1
 
    out=np.zeros((NN*NN1,3))
    out[:,0]=xx.transpose()
    out[:,1]=yy.transpose()
    out[:,2]=znew.transpose()
    np.savetxt(pathto+name,out, fmt='%.5e')
    print('Dat file saved!') 
    
def save_image(image,path):
    plt.figure(figsize=(15,10))
    plt.imshow(image,cmap=newcm1)
    cbar=plt.colorbar()
    plt.savefig(path,dpi=300,bbox_inches='tight')
    plt.close()

def linear_density(A, lambdalaser=808e-7):
    B=(A*1e14)/(4.46*lambdalaser)
    return(B)


def mean_density_slice(A,R, lambdalaser=808e-7):
    A=np.array(A)*1e14/(4.46*(lambdalaser)*R) #R in CM
    return(A)

def mean_density(A,R, lambdalaser=808e-7):
    for i in range(0,np.shape(A)[1],1):
        A[:,i]=A[:,i]*1e14/(4.46*(lambdalaser)*R) #R in CM
    return(A)


def calculus_abel(path, D,method,xstart,xfinish, axis,reverse, pixelsize):
    x_out,y_out=None, None
    dist_from_ax_to_border=min(np.shape(D)[0]-axis, axis)
    ystart=axis-dist_from_ax_to_border
    yfinish=axis+dist_from_ax_to_border
    
    D=np.copy(D[ystart:yfinish, xstart:xfinish])
    N,M=np.shape(D)
    
    if reverse==1: ##uper part
        D=np.flipud(D)
        D[0:N//2, 0:xfinish-xstart]=D[N//2:N,0:xfinish-xstart][::-1]
    if reverse==0:
        D[0:N//2, 0:xfinish-xstart]=D[N//2:N,0:xfinish-xstart][::-1]
    if reverse=='mean':
        D[0:N//2, 0:xfinish-xstart]=(D[0:N//2, 0:xfinish-xstart]+D[N//2:N,0:xfinish-xstart][::-1])/2
        D[N//2:N,0:xfinish-xstart]= D[0:N//2, 0:xfinish-xstart][::-1]
        
    result=np.zeros((N,M))
    resultphase=np.zeros((N,M))
    resultrad=np.zeros((N,M))
    resultshape=np.zeros((N,M))
    
    for qwe in range(0,M,1):
        print(100*qwe/M)
        S=np.copy(D[:,qwe])
        Nmin=len(D)//2
        Nmax=len(D)-2
        Sbl=np.zeros_like(S)
        Sbl[2:len(D)-2]=1
            
        if method==1:
            S=np.copy(D[Nmin:Nmax:1,qwe])
            f = [None] *(int((Nmax-Nmin)))
            
            try:  
                f=linear_consideration(S,f,Nmin,Nmax)
                ff=np.zeros_like(f)
                ff[:-int(len(f)/10)]=f[:-int(len(f)/10)]
                resultphase[int(N/2):((Nmax-Nmin)+int(N/2)):1,qwe]=ff
                resultphase[(int(N/2)-(Nmax-Nmin)):int(N/2):1,qwe]=ff[::-1]
 
                f=mean_density_slice(f,(Nmax-Nmin)*pixelsize*1e-4)
                ff=np.zeros_like(f)

                ff=f#ff[:-int(len(f)/10)]=f[:-int(len(f)/10)]
                result[int(N/2):((Nmax-Nmin)+int(N/2)):1,qwe]=ff
                result[(int(N/2)-(Nmax-Nmin))+1:int(N/2)+1:1,qwe]=ff[::-1]
            except:
                break
            
        if method==2:              
            S=np.copy(D[Nmin:Nmax:1,qwe])
            f = [None] *(int((Nmax-Nmin)))
            try:
                f=linear_consideration_mod(S,f,Nmin,Nmax)  
                ff=np.zeros_like(f)
                ff=np.zeros_like(f)
                ff[:-int(len(f)/10)]=f[:-int(len(f)/10)]
                resultphase[int(N/2):((Nmax-Nmin)+int(N/2)):1,qwe]=ff
                resultphase[(int(N/2)-(Nmax-Nmin)):int(N/2):1,qwe]=ff[::-1]
                
                f=mean_density_slice(f,(Nmax-Nmin)*pixelsize*1e-4)
                ff=np.zeros_like(f)
                ff[:-int(len(f)/10)]=f[:-int(len(f)/10)]
                result[int(N/2):((Nmax-Nmin)+int(N/2)):1,qwe]=ff
                result[(int(N/2)-(Nmax-Nmin))+1:int(N/2)+1:1,qwe]=ff[::-1]
            except:
                break
            
        if method==3:
            if ((2*Nmin-Nmax)>0):
                S=S[(Nmin-(Nmax-Nmin)):((Nmax-Nmin)+Nmin)]
                #S[0]=S[len(S)-1]=0
                f = [None] *(int((Nmax-Nmin)))
                try:
                    Bapp,app=Gegenberg_approx(S,18)
                    f=Gegenberg_abel(Bapp,S,18)
                    ff=np.zeros_like(f)
                    ff[int(len(f)/10):-int(len(f)/10)]=f[int(len(f)/10):-int(len(f)/10)]
                    resultphase[(int(N/2)-(Nmax-Nmin)):((Nmax-Nmin)+int(N/2)):1,qwe]=ff                        
                    f=mean_density_slice(f,(Nmax-Nmin)*pixelsize*1e-4)
                    ff=np.zeros_like(f)
                    ff[int(len(f)/10):-int(len(f)/10)]=f[int(len(f)/10):-int(len(f)/10)]
                    result[(int(N/2)-(Nmax-Nmin)):((Nmax-Nmin)+int(N/2)):1,qwe]=ff
                #err=Gegenberg_error(app,f,S,10)
                except:
                    print('error')
                    pass
            
            else:
                S=S[0:(2*Nmin)]
                S[0]=S[len(S)-1]=0
                f = [None] *(int(2*Nmin))
                ff=np.zeros_like(f)                
                try:
                    Bapp,app=Gegenberg_approx(S,18)
                    f=Gegenberg_abel(Bapp,S,18)
                    ff[int(len(f)/100):-int(len(f)/100)]=f[int(len(f)/100):-int(len(f)/100)]                    
                    resultphase[(int(N/2)-Nmin):(Nmin+int(N/2)):1,qwe]=ff

                    f=mean_density_slice(f,(Nmin)*pixelsize*1e-4)
                    ff=np.zeros_like(f)                
                    ff[int(len(f)/100):-int(len(f)/100)]=f[int(len(f)/100):-int(len(f)/100)]                    
                    result[(int(N/2)-Nmin):(Nmin+int(N/2)):1,qwe]=ff
                #err=Gegenberg_error(app,f,S,10)            
                except:
                    print('error')
                    break
        print(qwe, Nmin, Nmax)
        resultrad[Nmax,qwe]=1  
        resultrad[Nmin-(Nmax-Nmin),qwe]=1
        resultshape[:,qwe]=Sbl
        
    if method==4:
        D_shrink=cv2.resize(D,(1024,1024))
        x_lim=M*pixelsize
        y_lim=N*pixelsize
        x_array=M*pixelsize*np.arange(0,1,1/1024)
        y_array=N*pixelsize*np.arange(-0.5,0.5,1/1024)
        x_with_repeats, y_with_repeats = np.meshgrid(x_array,y_array)
        x_out=np.reshape(x_with_repeats, (len(x_with_repeats)**2, 1))#-TCC_z*pixelsize
        y_out=np.reshape(y_with_repeats, (len(y_with_repeats)**2, 1))
        
        Abel_Soft='K:\\Work\\PALS\\AgnieszkaSoftware\\AbelFFTC-for_Iurii\\AbelFFTC-for_Iurii\\'
        save(x_out,y_out,x_out, D_shrink, Abel_Soft,'Phase_to_Abel.dat')
        with open(Abel_Soft+'AbelFFTC.bat','w') as f:
            f.write('cd '+Abel_Soft+ '\n'+
                    'START /WAIT '+'AbelFFTC.exe '+'Phase_to_Abel.dat '+'Phase_to_Abel_Abelized.dat '+'gk_array1024.dat '+ str(int(-y_out[0]+y_out[-1]))+' '+str(int(np.amax(x_out)-np.amin(x_out)))+' 808 dist-B.txt AXIAL_distrib.dat LINEAR_DENS.dat CROSS_section.dat number_of_e.dat 0 -1154 1154 5 0 1500 2500 pos')
            f.close()
        run_batch_file(Abel_Soft+'AbelFFTC.bat')
        
        shutil.copy2(Abel_Soft+'Phase_to_Abel_Abelized.dat', path+'Phase_to_Abel_Abelized.dat')
        shutil.copy2(Abel_Soft+'AXIAL_distrib.dat', path+'AXIAL_distrib.dat')
        shutil.copy2(Abel_Soft+'CROSS_section.dat', path+'CROSS_section.dat')
        shutil.copy2(Abel_Soft+'LINEAR_DENS.dat', path+'LINEAR_DENS.dat')
        shutil.copy2(Abel_Soft+'number_of_e.dat', path+'number_of_e.dat')
        
        result,_,_,_=A1.readfile(path,'Phase_to_Abel_Abelized.dat', error=False)
        

    return(result,resultphase,resultrad,resultshape, x_out,y_out)

def doublefactorial(x):
    if type(x) == int and x >= 0:
        result = lambda x: result(x-2) * x if x > 0 else 1
        return result(x)
    else:
        raise TypeError
        
def alpha_from_Gege(p,m,k):
    alpha=np.zeros((k+1,k+1))
    for j in range(0,k+1,1):
        for n in range(0,j+1,1):
            alpha[n,j]=((-1/2)**(j-n))*(doublefactorial(2*(j+n)+1))/((factorial(2*n))*(factorial(j-n)))
    return(alpha[p,m])


def my_simple_integral(f,a,b,dx):
    i = a
    s = 0
    while i <= b:
        s += f[i]*dx
        i += 1
    return s
    
def Gegenberg_approx(S,k):
    B= [None]*(k+1)
    Gegen=np.zeros((k+1,len(S)))
    funct=np.zeros((k+1,len(S)))
    for j in range(0,k+1,1):
        for i in range(0,len(S),1):
            Gegen[j,i]=spec.eval_gegenbauer(2*j,3/2,2*i/len(S)-1)
            funct[j,i]=S[i]*Gegen[j,i]*sqrt(1-(2*i/len(S)-1)**2)
        B[j]=((4*j+3)/(2*(2*j+1)*(2*j+2)))*my_simple_integral(funct[j,:],0,len(S)-1,2/len(S))
        
    Summ=[0]*len(S)
    for i in range (0,len(S),1):
        for j in range(0,k+1,1):
            Summ[i]=Summ[i]+B[j]*Gegen[j,i]*sqrt(1-(2*i/len(S)-1)**2)
    #plt.plot(Summ)  
    #plt.plot(S)  
    return(B,Summ) 

def Gegenberg_abel(B,S,k):
    gamma=[0]*(k+1)
    for p in range(k,-1,-1):
        summa1=0
        for j in range(p,k+1,1):
            summa1=summa1+B[j]*alpha_from_Gege(p,j,k)
        summa2=0
        for n in range(0,p+1,1):
            summa2=summa2+spec.binom(p,n)*spec.binom(p-n,0)*((-1)**(p-n))/(p-n+0.5)
        summa3=0
        for l in range(p+1,k+1,1):
            summa4=0
            for n in range(0,l+1,1):
                summa4=summa4+spec.binom(l,n)*spec.binom(l-n,l-p)*((-1)**(2*l-n-p))/(l-n+0.5)
            summa3=summa3+gamma[l]*summa4
            
        gamma[p]=(summa1-summa3)/summa2    
    result1=[0]*len(S)
    for R in range(0,len(S),1):
        for l in range(0,k+1,1):
            result1[R]=result1[R]+gamma[l]*((2*R/len(S)-1)**(2*l))
    return(result1)

def Gegenberg_error(approx,result1,S,k):
    nu=0.02
    Ndif=[0]*len(S)
    Snew=[0]*len(S)
    N1=[0]*len(S)
    for i in range(0,100,1):
        for t in range(0,len(S),1):
            Snew[t]=S[t]*random.uniform(1-nu,1+nu)
        Bapp,appnenada=Gegenberg_approx(Snew,k)
        f=Gegenberg_abel(Bapp,Snew,k)
        for t in range(0,len(f),1):
            N1[t]=f[t]-result1[t]
            if abs(N1[t])>Ndif[t]:
                Ndif[t]=abs(N1[t])
    return(Ndif)
    
def linear_consideration(S,f,Nmin,Nmax):
    for i in range ((Nmax-Nmin)-1,-1,-1):    
        summa=0
        for k in range (i+1,(Nmax-Nmin),1):
            summa=summa+2*(sqrt((1+k)**2-(i)**2)-sqrt(k**2-(i)**2))*f[k]
        f[i]=(1/(2*(sqrt((i+1)**2-(i)**2)-sqrt((i)**2-(i)**2))))*((Nmax-Nmin)*S[i]-summa)
    return(f)
    
def linear_consideration_mod(S,f,Nmin,Nmax):
    for i in range (int(Nmax-Nmin)-1,-1,-1):    
        summa=0
        for k in range (i+1,int(Nmax-Nmin),1):
            b1=2*0.5*((k+1)*sqrt((k+1)**2-(i)**2)-k*sqrt((k)**2-(i)**2)-(i**2)*log((k+1+sqrt((k+1)**2-(i)**2))/(k+sqrt((k)**2-(i)**2))))
            if i!=0:
                b2=2*0.5*((k)*sqrt((k)**2-(i)**2)-(k-1)*sqrt((k-1)**2-(i)**2)-(i**2)*log((k+sqrt((k)**2-(i)**2))/((k-1)+sqrt((k-1)**2-(i)**2))))
            if i==0:
                b2=2*0.5*((k)*sqrt((k)**2-(i)**2)-(k-1)*sqrt((k-1)**2-(i)**2))
            a=b1-b2
            summa=summa+a*f[k]
        if i!=0:
            aii=2*0.5*((i+1)*sqrt((i+1)**2-(i)**2)-i*sqrt(i**2-(i)**2)-(i**2)*log((i+1+sqrt((i+1)**2-(i)**2))/(i+sqrt(i**2-(i)**2))))
        if i==0:
            aii=2*0.5*((i+1)*sqrt((i+1)**2-(i)**2)-i*sqrt(i**2-(i)**2))
        f[i]=(1/aii)*((Nmax-Nmin)*S[i]-summa)
    return(f)
    
cm1 = LinearSegmentedColormap.from_list("MyCmapName",[(141/255,29/255,126/255), (1/255,124/255,189/255),(0/255,168/255,120/255), (255/255,238/255,112/255),(252/255,129/255,0/255)],  N=50)
cm2 = LinearSegmentedColormap.from_list("MyCmapName",[(128/255,0/255,128/255),(0/255,0/255,205/255), (135/255,203/255,235/255), (1,1,1),(0/255,168/255,120/255), (255/255,238/255,112/255),(252/255,129/255,0/255)],  N=50)
cm3= LinearSegmentedColormap.from_list("MyCmapName",[(128/255,0/255,128/255),(0/255,0/255,205/255), (135/255,203/255,235/255),(0/255,168/255,120/255), (255/255,238/255,112/255),(252/255,129/255,0/255)],  N=50)

#cm1 = LinearSegmentedColormap.from_list("MyCmapName",['lightblue','b','red','darkred'],  N=50)
cm1_listed=cm1(np.linspace(0, 1, 256))
cm1_listed[:1, :] = np.array([1, 1, 1, 1])
newcm1 = ListedColormap(cm1_listed)
    
cm3_listed=cm3(np.linspace(0, 1, 256))
cm3_listed[:1, :] = np.array([1, 1, 1, 1])
newcm3 = ListedColormap(cm3_listed)

  
pathto='K:\\Work\\PALS\\57656\\57656_1e18\\3\\'    #'K:\\Work\\PALS\\Vega exp\\184\\'
scale=1160*2.61, 640*2.61           #1670, 2250 #y,z in um for vega
TCC_z= 639                          #2592
A=PI.ReadIdeaFile(pathto+'57656_1_Phase.txt')
width,height=np.shape(A)
onepix=statistics.mean([scale[0]/width, scale[1]/height]) # one pixel in um
 

A = A - np.mean(A[900:1100,300:500])           # A-np.mean(A[1000:2000,0:1000])
if np.mean(A[600:900,300:500])<-1:
    A=-A


   
A[:,:350]=0

#A[:,:1000]=0
A=(cv2.blur(A,(5,5)))
A=(cv2.blur(A,(5,5)))

A=A*(A>0.05)


### FLIP LR 

A=np.fliplr(A)

#A[:850,:]=0
'''sym=600
if (sym-width//2)>0:
    A[2*sym-width:600,:]=A[600:,:][::-1]'''

plt.imshow(A,cmap=newcm1)
cbar=plt.colorbar()
cbar.ax.tick_params(labelsize=24)
plt.xlabel('z, px',fontsize=32)
plt.ylabel('y, px',fontsize=32)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
plt.title('Phase')
plt.savefig(pathto+'Phase',dpi=300,bbox_inches='tight')
plt.close()

B=np.copy(A)
D=np.copy(A)
C=np.copy(A)

'''B=linear_density(A) 
plt.imshow(B,cmap=newcm1)
cbar=plt.colorbar()
cbar.ax.tick_params(labelsize=24)
cbar.set_label('$cm^{-2}$', labelpad=-40, y=1.07, rotation=0)
plt.xlabel('z, px',fontsize=32)
plt.ylabel('y, px',fontsize=32)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
plt.title('Linear Density')
plt.savefig(pathto+'Lin+Density',dpi=300,bbox_inches='tight')
plt.close()

D=mean_density(D, onepix*3000*1e-4) 
plt.imshow(D,cmap=newcm1)
cbar=plt.colorbar()
cbar.ax.tick_params(labelsize=24)
cbar.set_label('$cm^{-3}$', labelpad=-40, y=1.07, rotation=0)
plt.xlabel('z, px',fontsize=32)
plt.ylabel('y, px',fontsize=32)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
plt.title('Approx_Mean_Density')
plt.savefig(pathto+'Approx_Mean_Density',dpi=300,bbox_inches='tight')
plt.close()
'''

axis=600
xstart=0
xfinish=np.shape(D)[1]

result_down,resultphase,resultrad,resultshape, x_out,y_out=calculus_abel(pathto+'\\down\\',C,4,xstart,xfinish, axis, reverse=0, pixelsize=onepix)
save(x_out,y_out,x_out, result_down, pathto,'DOWN_PHASE_ABELIZED(DENSITY).dat')

dist_from_ax_to_border=min(np.shape(D)[0]-axis, axis)
ystart=axis-dist_from_ax_to_border
yfinish=axis+dist_from_ax_to_border

plt.imshow(result_down*(result_down>5e18),cmap=newcm1, extent=[-TCC_z*onepix,(xfinish-xstart-TCC_z)*onepix,-(yfinish-ystart)*onepix/2,(yfinish-ystart)*onepix/2])
cbar=plt.colorbar()
cbar.ax.tick_params(labelsize=24)
cbar.set_label('$cm^{-3}$', labelpad=-40, y=1.07, rotation=0)
plt.xlabel('z, px',fontsize=32)
plt.ylabel('y, px',fontsize=32)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
plt.title('Density_DOWN')
plt.savefig(pathto+'DENSITY DOWN',dpi=300,bbox_inches='tight')
plt.close()

#########
result_up,resultphase,resultrad,resultshape,_,_=calculus_abel(pathto+'\\up\\', C,4,xstart,xfinish, axis, reverse=1, pixelsize=onepix)
save(x_out,y_out,x_out, result_up, pathto,'UP_PHASE_ABELIZED(DENSITY).dat')

dist_from_ax_to_border=min(np.shape(D)[0]-axis, axis)
ystart=axis-dist_from_ax_to_border
yfinish=axis+dist_from_ax_to_border

plt.imshow(result_up*(result_up>5e18),cmap=newcm1, extent=[-TCC_z*onepix,(xfinish-xstart-TCC_z)*onepix,-(yfinish-ystart)*onepix/2,(yfinish-ystart)*onepix/2])
cbar=plt.colorbar()
cbar.ax.tick_params(labelsize=24)
cbar.set_label('$cm^{-3}$', labelpad=-40, y=1.07, rotation=0)
plt.xlabel('z, px',fontsize=32)
plt.ylabel('y, px',fontsize=32)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
plt.title('Density_UP')
plt.savefig(pathto+'DENSITY UP',dpi=300,bbox_inches='tight')
plt.close()

###
result_mean_old=(result_up+result_down)/2
result_mean,resultphase,resultrad,resultshape,_,_=calculus_abel(pathto+'\\mean\\', C,4,xstart,xfinish, axis, reverse='mean', pixelsize=onepix)

save(x_out,y_out,x_out, result_mean, pathto,'MEAN_PHASE_ABELIZED(DENSITY).dat')

result_mean=result_mean*(result_mean>1e18)
plt.imshow(result_mean*(result_mean>5e18),cmap=newcm1, extent=[-TCC_z*onepix,(xfinish-xstart-TCC_z)*onepix,-(yfinish-ystart)*onepix/2,(yfinish-ystart)*onepix/2])
cbar=plt.colorbar()
cbar.ax.tick_params(labelsize=24)
cbar.set_label('$cm^{-3}$', labelpad=-40, y=1.07, rotation=0)
plt.xlabel('z, px',fontsize=32)
plt.ylabel('y, px',fontsize=32)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
plt.title('Density_MEAN')
plt.savefig(pathto+'MEAN DENSITY',dpi=300,bbox_inches='tight')
plt.close()

np.savetxt(pathto+'result_down.dat', cv2.resize(result_up,(1024,1024)))
np.savetxt(pathto+'result_up.dat', cv2.resize(result_down,(1024,1024)) )
np.savetxt(pathto+'result_mean.dat', cv2.resize(result_mean,(1024,1024)) )

for sost in ['mean','up','down']:
    path=pathto+'\\'+sost+'\\'
    lin_dens = np.loadtxt(path+'LINEAR_DENS.dat')
    plt.plot(lin_dens[:,0],lin_dens[:,1], label=sost)
    plt.xlabel('z, um',fontsize=32)
    plt.ylabel(r'$N_e$ [cm$^{-1}$]',fontsize=32)
    plt.legend()
    plt.ylim(0, 5e17)
    plt.title('DENSITY LIMIT 0')
    plt.savefig(path+'Linear_Density'+sost,dpi=300,bbox_inches='tight')
    plt.close()
    
def lin_dens_calc(result, scale):
    linear=[]
    new_pix_size_y=scale[0]/1024
    new_pix_size_z=scale[1]/1024    
    summa=0
    for i in range(np.shape(result)[0]):
        for j in range(np.shape(result)[1]//2):
           summa=summa+result[j,i]*2*pi*(np.shape(result)[1]//2-j)*new_pix_size_y *1e-8
        linear.append(summa)
        summa=0
    return(linear)


to_plot_down=lin_dens_calc(result_down*(result_down>0), scale)
to_plot_up=lin_dens_calc(result_up*(result_up>0), scale)
to_plot_mean=lin_dens_calc(result_mean*(result_mean>0), scale)

plt.plot(lin_dens[:,0],to_plot_mean, label='mean')
plt.plot(lin_dens[:,0],to_plot_up, label='up')
plt.plot(lin_dens[:,0],to_plot_down, label='down')
plt.xlabel('z, um',fontsize=32)
plt.ylabel(r'$N_e$ [cm$^{-1}$]',fontsize=32)
plt.title('DENSITY LIMIT 0')
plt.legend()
plt.ylim(0, 5e17)

def particle_amount(to_plot, scale, TCC_z):
    new_pix_size_y=scale[0]/1024
    new_pix_size_z=scale[1]/1024 # in micrometers
    horizon_dim=np.shape(A)[1]
    TCC_in_shinked_px=TCC_z*1024//horizon_dim
    N_before=sum(to_plot[:TCC_in_shinked_px])*new_pix_size_z * 1e-4
    N_after= sum(to_plot[TCC_in_shinked_px:])*new_pix_size_z * 1e-4
    return(N_before, N_after)
    
    
N_before, N_after =  particle_amount(lin_dens[:,1], scale, TCC_z)  

    
    