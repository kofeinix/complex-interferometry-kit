# -*- coding: utf-8 -*-
"""
Created on Sun Oct 28 02:29:50 2018

@author: Юрий
"""
import math
from math import sqrt, pi, log
import numpy as np
import matplotlib.pyplot as plt 
import matplotlib.cm as cm 
import matplotlib.axes as ax
import cv2
import scipy.special as spec
import scipy.integrate as integrate
import random
import My_Colormaps
from scipy import signal

def ReadIdeaFile(infilename):
    A = np.loadtxt(infilename)
    np.shape(A)
    return(A)

def show_new_image(imagee):
    plt.figure(figsize=(15,15))
    plt.imshow(imagee,cmap=cm.Paired)
    cbar=plt.colorbar()
    
def save_image(image,path):
    plt.figure(figsize=(15,15))
    plt.imshow(image,cmap=My_Colormaps.my_inv)
    cbar=plt.colorbar()
    plt.savefig(path,dpi=300,bbox_inches='tight')
    
def linear_density(A):
    B=(A*1e14)/(4.46*808e-7)
    #show_new_image(B)
    return(B)
def density(A,R):
    for i in range(0,len(A),1):
        A[i]=A[i]*1e14/(4.46*(808e-7)*R)
    #show_new_image(A)
    return(A)

def linear_density_msu(A):
    B=(A*1e14)/(4.46*800e-7)
    #show_new_image(B)
    return(B)
def density_msu(A,R):
    for i in range(0,len(A),1):
        A[i]=A[i]*1e14/(4.46*(800e-7)*R)
    #show_new_image(A)
    return(A)

def density_msu_gas(A,R):
    K_gd = 0.16/(0.15*1e23) #2*3.14*1.64e-24
    for i in range(0,len(A),1):
        A[i]=A[i]*(800e-7)/(R*K_gd)
    #show_new_image(A)
    return(A)

      


def doublefactorial(x):
    if type(x) == int and x >= 0:
        result = lambda x: result(x-2) * x if x > 0 else 1
        return result(x)
    else:
        raise TypeError

def deleteborderNaN(inputfile):
    temp=inputfile[1,1]
    for i in range (0,np.shape(inputfile)[0],1):
        print(i/np.shape(inputfile)[0],'percent')
        for j in range (0,np.shape(inputfile)[1],1):
            if math.isfinite(inputfile[i,j])==True:
                temp=inputfile[i,j]
            if math.isfinite(inputfile[i,j])==False:
                inputfile[i,j]=temp
    return(inputfile)
    

def findwheretocut(inputfile):
    r=l=u=b=0
    for i in range (0,np.shape(inputfile)[0],1):
        for j in range (0,np.shape(inputfile)[1]-1,1):
            if (math.isfinite(inputfile[i,j])==True and math.isfinite(inputfile[i,j+1])==False):
                right=j
                r=1
            if (math.isfinite(inputfile[i,j])==False and math.isfinite(inputfile[i,j+1])==True):
                left=j+1
                l=1
        if r+l==2:
            print(left,right)
            break
        else:
            r=l=0
            
    for j in range (0,np.shape(inputfile)[1],1):
        for i in range (0,np.shape(inputfile)[0]-1,1):
            if (math.isfinite(inputfile[i,j])==True and math.isfinite(inputfile[i+1,j])==False):
                bottom=i
                b=1
            if (math.isfinite(inputfile[i,j])==False and math.isfinite(inputfile[i+1,j])==True):
                upper=i+1
                u=1
        if b+u==2:
            print(upper,bottom)
            break
        else:
            b=u=0
    return(left,right,upper,bottom)
    
def alpha_from_Gege(p,m,k):
    alpha=np.zeros((k+1,k+1))
    for j in range(0,k+1,1):
        for n in range(0,j+1,1):
            alpha[n,j]=((-1/2)**(j-n))*(doublefactorial(2*(j+n)+1))/((math.factorial(2*n))*(math.factorial(j-n)))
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
    
def calculus_abel_right(D,NminGiven,NmaxGiven,N,M,method,xstart,xfinish):
    result=np.zeros((N,M))
    resultphase=np.zeros((N,M))
    resultrad=np.zeros((N,M))
    resultshape=np.zeros((N,M))
    
    for qwe in range(xstart,xfinish,-1):
        S=np.copy(D[:,qwe])
        if NminGiven==1:
            pctmax=0.5*np.amax(S)  
            for pp in range(0,len(S),1):
                if abs(S[pp]-pctmax)<np.amax(S)/10:
                    Nlft=pp
                    break
            for pp in range(len(S)-1,Nlft,-1):
                if abs(S[pp]-pctmax)<np.amax(S)/10:
                    Nrght=pp 
                    break
            Nmin=int((Nlft+Nrght)/2)
        else:
            Nmin=NminGiven
            
        Nmax=NmaxGiven
        Sbl=1
        if NmaxGiven==-10:
            window = (signal.gaussian(len(S), std=200))
            window=window/np.amax(window)
            window=np.roll(window,int(Nmin-N/2))
            kek=window*S
            findbound=0.05
            Sbl=(S>0.05)
            
            for i in range(Nmin,len(S),1):
                if kek[i]<findbound:
                    Nmax=i
                    break
            if Nmax==NmaxGiven:
                Nmax=511
    
        
        if NmaxGiven==-2:
            Nmax=Nmin+800
            
        if NmaxGiven==-1:
            Nmax=len(S)-1000
            for dd in range(Nmin,len(S),1):
                if S[dd]<0.1*S[Nmin]:
                    Nmax=dd
                    break
                
        if NmaxGiven=='ABSOLUTE':
            Sbl=cv2.blur(S,(10,10))
            findbound=0.1
            for i in range(len(S)-1, Nmin,-1):
                if Sbl[i]>=findbound:
                    Nmax=i
                    break                
            if Nmax==NmaxGiven:
                Nmax=Nmin       
            Sbl=(S>=0.1)
            
        if NmaxGiven=='BORDER':
            Sbl=np.zeros_like(S)
            Nmax=len(D)-2
            Sbl[2:1022]=1


        if (Nmax>len(S)):
            Nmax=len(S)-100
            
        if ((Nmax-Nmin)>int(N/2)):
            Nmax=int(N/2)+Nmin-1
            
        if method==1:
            S=np.copy(D[Nmin:Nmax:1,qwe])
            f = [None] *(int((Nmax-Nmin)))
            
            try:  
                f=linear_consideration(S,f,Nmin,Nmax)
                ff=np.zeros_like(f)
                if NmaxGiven=='ABSOLUTE':
                    ff=f
                else:
                    ff[:-int(len(f)/10)]=f[:-int(len(f)/10)]
                resultphase[int(N/2):((Nmax-Nmin)+int(N/2)):1,qwe]=ff
                resultphase[(int(N/2)-(Nmax-Nmin)):int(N/2):1,qwe]=ff[::-1]
 
                f=density(f,(Nmax-Nmin)*3.66/10000)
                ff=np.zeros_like(f)
                if NmaxGiven=='ABSOLUTE':
                    ff=f
                else:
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
                if NmaxGiven=='ABSOLUTE':
                    ff=f
                else:
                    ff[:-int(len(f)/10)]=f[:-int(len(f)/10)]
                resultphase[int(N/2):((Nmax-Nmin)+int(N/2)):1,qwe]=ff
                resultphase[(int(N/2)-(Nmax-Nmin)):int(N/2):1,qwe]=ff[::-1]
                
                f=density(f,(Nmax-Nmin)*3.66/10000)
                ff=np.zeros_like(f)
                if NmaxGiven=='ABSOLUTE':
                    ff=f
                else:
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
                    if NmaxGiven=='ABSOLUTE':
                        ff=f
                    else:
                        ff[int(len(f)/10):-int(len(f)/10)]=f[int(len(f)/10):-int(len(f)/10)]
                    resultphase[(int(N/2)-(Nmax-Nmin)):((Nmax-Nmin)+int(N/2)):1,qwe]=ff                        
                    f=density(f,(Nmax-Nmin)*3.66/10000)
                    ff=np.zeros_like(f)
                    if NmaxGiven=='ABSOLUTE':
                        ff=f
                    else:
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

                    f=density(f,(Nmin)*3.66/10000)
                    ff=np.zeros_like(f)                
                    ff[int(len(f)/100):-int(len(f)/100)]=f[int(len(f)/100):-int(len(f)/100)]                    
                    result[(int(N/2)-Nmin):(Nmin+int(N/2)):1,qwe]=ff
                #err=Gegenberg_error(app,f,S,10)
                except:
                    print('error')
                    break
        print(qwe, Nmin, Nmax, )
        resultrad[Nmax,qwe]=1  
        resultrad[Nmin-(Nmax-Nmin),qwe]=1
        resultshape[:,qwe]=Sbl
        #result[Nmin:Nmax:1,qwe]=f
        #result[(2*Nmin-Nmax):Nmin:1,qwe]=f[::-1]

    return(result,resultphase,resultrad,resultshape)

def calculus_abel_vlac(D,NminGiven,NmaxGiven,N,M,method,xstart,xfinish, py):
    result=np.zeros((N,M))
    resultphase=np.zeros((N,M))
    resultrad=np.zeros((N,M))
    resultshape=np.zeros((N,M))
    
    for qwe in range(xstart,xfinish,-1):
        S=np.copy(D[:,qwe])
        if NminGiven==1:
            pctmax=0.5*np.amax(S)  
            for pp in range(0,len(S),1):
                if abs(S[pp]-pctmax)<np.amax(S)/10:
                    Nlft=pp
                    break
            for pp in range(len(S)-1,Nlft,-1):
                if abs(S[pp]-pctmax)<np.amax(S)/10:
                    Nrght=pp 
                    break
            Nmin=int((Nlft+Nrght)/2)
        else:
            Nmin=NminGiven
            
        Nmax=NmaxGiven
        Sbl=1
        if NmaxGiven==-10:
            window = (signal.gaussian(len(S), std=200))
            window=window/np.amax(window)
            window=np.roll(window,int(Nmin-N/2))
            kek=window*S
            findbound=0.05
            Sbl=(S>0.05)
            
            for i in range(Nmin,len(S),1):
                if kek[i]<findbound:
                    Nmax=i
                    break
            if Nmax==NmaxGiven:
                Nmax=511
    
        
        if NmaxGiven==-2:
            Nmax=Nmin+800
            
        if NmaxGiven==-1:
            Nmax=len(S)-1000
            for dd in range(Nmin,len(S),1):
                if S[dd]<0.1*S[Nmin]:
                    Nmax=dd
                    break
                
        if NmaxGiven=='ABSOLUTE':
            Sbl=cv2.blur(S,(10,10))
            findbound=0.1
            for i in range(len(S)-1, Nmin,-1):
                if Sbl[i]>=findbound:
                    Nmax=i
                    break                
            if Nmax==NmaxGiven:
                Nmax=Nmin       
            Sbl=(S>=0.1)
            
        if NmaxGiven=='BORDER':
            Sbl=np.zeros_like(S)
            Nmax=len(D)-2
            Sbl[2:1022]=1


        if (Nmax>len(S)):
            Nmax=len(S)-100
            
        if ((Nmax-Nmin)>int(N/2)):
            Nmax=int(N/2)+Nmin-1
            
        if method==1:
            S=np.copy(D[Nmin:Nmax:1,qwe])
            f = [None] *(int((Nmax-Nmin)))
            
            try:  
                f=linear_consideration(S,f,Nmin,Nmax)
                ff=np.zeros_like(f)
                if NmaxGiven=='ABSOLUTE':
                    ff=f
                else:
                    ff[:-int(len(f)/10)]=f[:-int(len(f)/10)]
                resultphase[int(N/2):((Nmax-Nmin)+int(N/2)):1,qwe]=ff
                resultphase[(int(N/2)-(Nmax-Nmin)):int(N/2):1,qwe]=ff[::-1]
 
                f=density(f,(Nmax-Nmin)*py/10000)
                ff=np.zeros_like(f)
                if NmaxGiven=='ABSOLUTE':
                    ff=f
                else:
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
                if NmaxGiven=='ABSOLUTE':
                    ff=f
                else:
                    ff[:-int(len(f)/10)]=f[:-int(len(f)/10)]
                resultphase[int(N/2):((Nmax-Nmin)+int(N/2)):1,qwe]=ff
                resultphase[(int(N/2)-(Nmax-Nmin)):int(N/2):1,qwe]=ff[::-1]
                
                f=density(f,(Nmax-Nmin)*py/10000)
                ff=np.zeros_like(f)
                if NmaxGiven=='ABSOLUTE':
                    ff=f
                else:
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
                    if NmaxGiven=='ABSOLUTE':
                        ff=f
                    else:
                        ff[int(len(f)/10):-int(len(f)/10)]=f[int(len(f)/10):-int(len(f)/10)]
                    resultphase[(int(N/2)-(Nmax-Nmin)):((Nmax-Nmin)+int(N/2)):1,qwe]=ff                        
                    f=density(f,(Nmax-Nmin)*py/10000)
                    ff=np.zeros_like(f)
                    if NmaxGiven=='ABSOLUTE':
                        ff=f
                    else:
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

                    f=density(f,(Nmin)*py/10000)
                    ff=np.zeros_like(f)                
                    ff[int(len(f)/100):-int(len(f)/100)]=f[int(len(f)/100):-int(len(f)/100)]                    
                    result[(int(N/2)-Nmin):(Nmin+int(N/2)):1,qwe]=ff
                #err=Gegenberg_error(app,f,S,10)
                except:
                    print('error')
                    break
        print(qwe, Nmin, Nmax, )
        resultrad[Nmax,qwe]=1  
        resultrad[Nmin-(Nmax-Nmin),qwe]=1
        resultshape[:,qwe]=Sbl
        #result[Nmin:Nmax:1,qwe]=f
        #result[(2*Nmin-Nmax):Nmin:1,qwe]=f[::-1]

    return(result,resultphase,resultrad,resultshape)



def calculus_abel_msu(D,NminGiven,NmaxGiven,N,M,method,xstart,xfinish, pixelsize=1.2e-4):
    result=np.zeros((N,M))
    resultphase=np.zeros((N,M))
    resultrad=np.zeros((N,M))
    resultshape=np.zeros((N,M))
    
    for qwe in range(xstart,xfinish,-1):
        S=np.copy(D[:,qwe])
        if NminGiven==1:
            pctmax=0.5*np.amax(S)  
            for pp in range(0,len(S),1):
                if abs(S[pp]-pctmax)<np.amax(S)/10:
                    Nlft=pp
                    break
            for pp in range(len(S)-1,Nlft,-1):
                if abs(S[pp]-pctmax)<np.amax(S)/10:
                    Nrght=pp 
                    break
            Nmin=int((Nlft+Nrght)/2)
        else:
            Nmin=NminGiven
            
        Nmax=NmaxGiven
        Sbl=1
        if NmaxGiven==-10:
            window = (signal.gaussian(len(S), std=200))
            window=window/np.amax(window)
            window=np.roll(window,int(Nmin-N/2))
            kek=window*S
            findbound=0.05
            Sbl=(S>0.05)
            
            for i in range(Nmin,len(S),1):
                if kek[i]<findbound:
                    Nmax=i
                    break
            if Nmax==NmaxGiven:
                Nmax=511
    
        
        if NmaxGiven==-2:
            Nmax=Nmin+800
            
        if NmaxGiven==-1:
            Nmax=len(S)-1000
            for dd in range(Nmin,len(S),1):
                if S[dd]<0.1*S[Nmin]:
                    Nmax=dd
                    break
                
        if NmaxGiven=='ABSOLUTE':
            Sbl=cv2.blur(S,(10,10))
            findbound=0.1
            for i in range(len(S)-1, Nmin,-1):
                if Sbl[i]>=findbound:
                    Nmax=i
                    break                
            if Nmax==NmaxGiven:
                Nmax=Nmin       
            Sbl=(S>=0.1)
            
        if NmaxGiven=='BORDER':
            Sbl=np.zeros_like(S)
            Nmax=len(D)-2
            Sbl[2:1022]=1


        if (Nmax>len(S)):
            Nmax=len(S)-100
            
        if ((Nmax-Nmin)>int(N/2)):
            Nmax=int(N/2)+Nmin-1
            
        if method==1:
            S=np.copy(D[Nmin:Nmax:1,qwe])
            f = [None] *(int((Nmax-Nmin)))
            
            try:  
                f=linear_consideration(S,f,Nmin,Nmax)
                ff=np.zeros_like(f)
                if NmaxGiven=='ABSOLUTE':
                    ff=f
                else:
                    ff[:-int(len(f)/10)]=f[:-int(len(f)/10)]
                resultphase[int(N/2):((Nmax-Nmin)+int(N/2)):1,qwe]=ff
                resultphase[(int(N/2)-(Nmax-Nmin)):int(N/2):1,qwe]=ff[::-1]
 
                f=density_msu_gas(f,(Nmax-Nmin)*pixelsize)
                ff=np.zeros_like(f)
                if NmaxGiven=='ABSOLUTE':
                    ff=f
                else:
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
                if NmaxGiven=='ABSOLUTE':
                    ff=f
                else:
                    ff[:-int(len(f)/10)]=f[:-int(len(f)/10)]
                resultphase[int(N/2):((Nmax-Nmin)+int(N/2)):1,qwe]=ff
                resultphase[(int(N/2)-(Nmax-Nmin)):int(N/2):1,qwe]=ff[::-1]
                
                f=density_msu_gas(f,(Nmax-Nmin)*pixelsize)
                ff=np.zeros_like(f)
                if NmaxGiven=='ABSOLUTE':
                    ff=f
                else:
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
                    if NmaxGiven=='ABSOLUTE':
                        ff=f
                    else:
                        ff[int(len(f)/10):-int(len(f)/10)]=f[int(len(f)/10):-int(len(f)/10)]
                    resultphase[(int(N/2)-(Nmax-Nmin)):((Nmax-Nmin)+int(N/2)):1,qwe]=ff                        
                    f=density_msu_gas(f,(Nmax-Nmin)*pixelsize)
                    ff=np.zeros_like(f)
                    if NmaxGiven=='ABSOLUTE':
                        ff=f
                    else:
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

                    f=density_msu_gas(f,(Nmin)*pixelsize)
                    ff=np.zeros_like(f)                
                    ff[int(len(f)/100):-int(len(f)/100)]=f[int(len(f)/100):-int(len(f)/100)]                    
                    result[(int(N/2)-Nmin):(Nmin+int(N/2)):1,qwe]=ff
                #err=Gegenberg_error(app,f,S,10)
                except:
                    print('error')
                    break
        print(qwe, Nmin, Nmax, )
        resultrad[Nmax,qwe]=1  
        resultrad[Nmin-(Nmax-Nmin),qwe]=1
        resultshape[:,qwe]=Sbl
        #result[Nmin:Nmax:1,qwe]=f
        #result[(2*Nmin-Nmax):Nmin:1,qwe]=f[::-1]

    return(result,resultphase,resultrad,resultshape)

def calculus_abel_magnetic(D,N,M,method,xstart,xfinish,resultrad, ignoreborder=False):
    result=np.zeros((N,M))
    result_like_dens=np.zeros((N,M))

    lllll=0
    for qwe in range(xstart,xfinish,-1):
        try:
            S=D[:,qwe]
        
            for i in range(N-1,int(N/2),-1):
                if resultrad[i,qwe]==1:
                    Nmin1=i
                    break
            for i in range(0,int(N/2),1):
                if resultrad[i,qwe]==1:
                    Nmin2=i
                    break        
            if ignoreborder==True:
                Nmin1=1023
                Nmin2=1
            Rad=int(abs((Nmin1-Nmin2)/2))
            Ncenter=int((np.shape(D)[0]/2))
            Nmin=int(Ncenter-Rad)
            Nmax=int(Ncenter+Rad)
        
            if method==1:
                S=S[int(Ncenter):Ncenter+Rad:1]
                f = [None] *(int((Nmax-Ncenter)))
                f=linear_consideration(S,f,Ncenter,Nmax)            
                ff=np.zeros_like(f)
                ff[:]=f[:]
                try:
                    result[int(N/2):Rad+int(N/2):1,qwe]=ff
                    result[int(N/2)-Rad+1:int(N/2)+1:1,qwe]=ff[::-1]
                

                except:
                    break
            
            if method==2:  
                S=S[int(Ncenter):int(Nmax):1]
                f = [None] *(int((Nmax-Ncenter)))
                f=linear_consideration_mod(S,f,Ncenter,Nmax) 
                ff=np.zeros_like(f)
                ff[:]=f[:]

                try:
                    result[int(N/2):Rad+int(N/2):1,qwe]=ff
                    result[int(N/2)-Rad+1:int(N/2)+1:1,qwe]=ff[::-1]
                    result[int(N/2),qwe]=(result[int(N/2)+1,qwe]+result[int(N/2)-1,qwe])/2
                    result_like_dens[:,qwe]=density(np.copy(result)[:,qwe],abs(Ncenter-Nmax)*3.66/10000)
                except:
                    break
                
            if method==3:
                S=S[int(Nmin):int(Nmax)]
                f = [None] *(int((Nmax-Nmin)))
                try:
                    Bapp,app=Gegenberg_approx(S,18)
                    f=Gegenberg_abel(Bapp,S,18)
                    ff=np.zeros_like(f)
                    ff[int(len(f)/10):-int(len(f)/10)]=f[int(len(f)/10):-int(len(f)/10)]
                    result[int(Ncenter-Rad):int(Ncenter+Rad):1,qwe]=ff
                    result_like_dens[:,qwe]=density(np.copy(result)[:,qwe],abs(Ncenter-Nmax)*3.66/10000)

                    #err=Gegenberg_error(app,f,S,10)
                except:
                    print('error')
                    break
                
            if method==4:
                onepix=3.66/10000
                summa=0
                S=S[int(Ncenter):int(Nmax):1]
                f = [None] *(int((Nmax-Ncenter)))
                yyy=np.arange(len(S))*3.66e-4
                dy=3.66e-4
                
                try:
                    Sprime = np.gradient(S, dy)
                except:
                    pass
                for i in range (0,len(S),1):
                    for y in range(i,len(S),1):
                        try:
                            summa=summa+Sprime[y]*sqrt(1/(((y)*onepix)**2-((i)*onepix)**2))*onepix
                        except:
                            pass
                    f[i]=(-1/3.1415926536)*(summa)
                    summa=0        
                result[int(N/2):Rad+int(N/2):1,qwe]=f
                result[int(N/2)-Rad+1:int(N/2)+1:1,qwe]=f[::-1]
                result_like_dens[:,qwe]=density(np.copy(result)[:,qwe],1)

               
            print(qwe,'Center=',Ncenter,'Nmin=', Nmin, 'Nmax=',Nmax)
        except:
            print('cant for this distribution')
            pass
        #result[Nmin:Nmax:1,qwe]=f
        #result[(2*Nmin-Nmax):Nmin:1,qwe]=f[::-1]

    return(result,result_like_dens)



def calculus_abel_magnetic1(D,N,M,method,xstart,xfinish,resultrad, py, ignoreborder=False):
    result=np.zeros((N,M))
    result_like_dens=np.zeros((N,M))

    lllll=0
    for qwe in range(xstart,xfinish,-1):
        try:
            S=D[:,qwe]
        
            for i in range(N-1,int(N/2),-1):
                if resultrad[i,qwe]==1:
                    Nmin1=i
                    break
            for i in range(0,int(N/2),1):
                if resultrad[i,qwe]==1:
                    Nmin2=i
                    break        
            if ignoreborder==True:
                Nmin1=1023
                Nmin2=1
            Rad=int(abs((Nmin1-Nmin2)/2))
            Ncenter=int((np.shape(D)[0]/2))
            Nmin=int(Ncenter-Rad)
            Nmax=int(Ncenter+Rad)
        
            if method==1:
                S=S[int(Ncenter):Ncenter+Rad:1]
                f = [None] *(int((Nmax-Ncenter)))
                f=linear_consideration(S,f,Ncenter,Nmax)            
                ff=np.zeros_like(f)
                ff[:]=f[:]
                try:
                    result[int(N/2):Rad+int(N/2):1,qwe]=ff
                    result[int(N/2)-Rad+1:int(N/2)+1:1,qwe]=ff[::-1]
                    result[int(N/2),qwe]=(result[int(N/2)+1,qwe]+result[int(N/2)-1,qwe])/2
                    result_like_dens[:,qwe]=density(np.copy(result)[:,qwe],abs(Ncenter-Nmax)*py/10000)
                except:
                    break
            
            if method==2:  
                S=S[int(Ncenter):int(Nmax):1]
                f = [None] *(int((Nmax-Ncenter)))
                f=linear_consideration_mod(S,f,Ncenter,Nmax) 
                ff=np.zeros_like(f)
                ff[:]=f[:]

                try:
                    result[int(N/2):Rad+int(N/2):1,qwe]=ff
                    result[int(N/2)-Rad+1:int(N/2)+1:1,qwe]=ff[::-1]
                    result[int(N/2),qwe]=(result[int(N/2)+1,qwe]+result[int(N/2)-1,qwe])/2
                    result_like_dens[:,qwe]=density(np.copy(result)[:,qwe],abs(Ncenter-Nmax)*py/10000)
                except:
                    break
                
            if method==3:
                S=S[int(Nmin):int(Nmax)]
                f = [None] *(int((Nmax-Nmin)))
                try:
                    Bapp,app=Gegenberg_approx(S,18)
                    f=Gegenberg_abel(Bapp,S,18)
                    ff=np.zeros_like(f)
                    ff[int(len(f)/10):-int(len(f)/10)]=f[int(len(f)/10):-int(len(f)/10)]
                    result[int(Ncenter-Rad):int(Ncenter+Rad):1,qwe]=ff
                    result_like_dens[:,qwe]=density(np.copy(result)[:,qwe],abs(Ncenter-Nmax)*py/10000)

                    #err=Gegenberg_error(app,f,S,10)
                except:
                    print('error')
                    break
                
            if method==4:
                summa=0
                S=S[int(Ncenter):int(Nmax):1]
                f = [None] *(int((Nmax-Ncenter)))
                dy=py/1000
                yyy=np.arange(len(S))*dy
                
                try:
                    Sprime = np.gradient(S, dy)
                except:
                    pass
                for i in range (0,len(S),1):
                    for y in range(i,len(S),1):
                        try:
                            summa=summa+Sprime[y]*sqrt(1/(((y)*py)**2-((i)*py)**2))*py
                        except:
                            pass
                    f[i]=(-1/3.1415926536)*(summa)
                    summa=0        
                result[int(N/2):Rad+int(N/2):1,qwe]=f
                result[int(N/2)-Rad+1:int(N/2)+1:1,qwe]=f[::-1]
                result_like_dens[:,qwe]=density(np.copy(result)[:,qwe],1)

               
            print(qwe,'Center=',Ncenter,'Nmin=', Nmin, 'Nmax=',Nmax)
        except:
            print('cant for this distribution')
            pass
        #result[Nmin:Nmax:1,qwe]=f
        #result[(2*Nmin-Nmax):Nmin:1,qwe]=f[::-1]

    return(result,result_like_dens)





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
    
def make(pathto,areNANs):  
    A2=ReadIdeaFile(pathto+'broh.dat')
    #A3=ReadIdeaFile(pathto+'DCT.dat')
    A4=ReadIdeaFile(pathto+'step.dat')
    A5=ReadIdeaFile(pathto+'spiral.dat')
    if areNANs==True:
        left,right,upper,bottom=findwheretocut(A2)
        A2=A2[upper:bottom,left:right]
        #A3=A3[upper:bottom,left:right]
        A4=A4[upper:bottom,left:right]
        A5=A5[upper:bottom,left:right]
        
    A=np.zeros_like(A2)
    width,height=np.shape(A)
    for i in range(0,width,1):
        print(i)
        for j in range(0,height,1):
            if math.isfinite(A2[i,j])==False:
                A2[i,j]=A2[i-20,j-20]
                
    for i in range(0,width,1):
        print(i)
        for j in range(0,height,1):
            if math.isfinite(A4[i,j])==False:
                A4[i,j]=A4[i-5,j-5]  
                
    for i in range(0,width,1):
        print(i)
        for j in range(0,height,1):
            if math.isfinite(A5[i,j])==False:
                A5[i,j]=A5[i-5,j-5]
                
    for i in range(0,width,1):
        print(i)
        for j in range(0,height,1):
            if math.isfinite(A2[i,j])==False:
                A[i,j]=(A4[i,j]+A5[i,j])/2
            else:
                A[i,j]=(A2[i,j]+A4[i,j]+A5[i,j])/3
    #A4=cv2.blur(A,(10,10))
    A=cv2.blur(A,(10,10))  
    B=A
    D=A
        

    B=np.rot90(B)
    save_image(B,pathto+'Phase.png')
    B=linear_density(B) 
    #show_new_image(A)
    save_image(B,pathto+'Lineardens.png')
    #show_new_image(D)    
    D=(np.rot90(D))   
    N,M=np.shape(D)
    D = cv2.blur(D,(5,5))
    #to avoid strange peaks in final abel
    #result=calculus_abel_right(D,850) #-1 to select auto mode
    '''
    AA=np.amin(D[:,1400:1750])
    for i in range(0,np.shape(D)[1],1):
        D[:,i]=D[:,i]-AA
    plt.plot(D[:,1670])

    '''
    result,resultphase=calculus_abel_right(D,1500,N,M,3,1800,1400) #-1 instead of 850 to select auto mode
    result = cv2.blur(result,(5,5))
    save_image(result,pathto+'Real_Dens_right3.png')

    result1,resultphase1=calculus_abel_right(D,1500,N,M,2,1800,1400) #-1 instead of 850 to select auto mode
    result1 = cv2.blur(result1,(5,5))
    save_image(result1,pathto+'Real_Dens_right2.png')
    
    #result1=calculus_abel_left(D,200,N,M,1) #-1 to select auto mode

    #result3=np.empty_like(result)
    #result3=(result>0.001*np.amax(result))*result
    #show_new_image(result3[500:1500,1400:1800])
    #save_image(result3[500:1500,1400:1800],pathto+'Real_Dens_right3_cut11111.png')

    #result4=np.empty_like(result1)
    #result4=(result1>0.01*np.amax(result1))*result1
    #save_image(result4[500:1500,1400:1800],pathto+'Real_Dens_right2_cut11111.png')
  
    return(result,result1,D)

#result2,result1,D=make('K:\\Work\\PALS\\52288_3\\',True)

#result3 = cv2.blur(result3,(5,5))
#show_new_image(result1)

#save_image(result3,'K:\\Work\\PALS\\52280_3\\Cut\\Real_Dens_right_cut_blurred_Geg.png')

#plt.plot(result2[:,220]==result1[:,220])


#plt.savefig('K:\\Work\\PALS\\52280_3\\Cut\\compare200',dpi=300,bbox_inches='tight')



#plt.plot(result[:,qwe])
#plt.imshow(result)


'''
plt.plot(scipy.ndimage.filters.gaussian_filter1d(S,5),label='Экспериментальная фунция')
plt.plot(app,label='Аппроксимация полиномом 18 порядка')
plt.plot(ff,label='Преобразованная по Абелю функция, отн.ед.')
plt.legend(loc='upper right')
plt.ylim(0, 1.4)
plt.ylabel("Сдвиг полос")
plt.xlabel("x, пикс")


D=D-AA
plt.plot(A3[1500,:])
plt.plot(A2[1780,:])
plt.plot(A[1780,:])
plt.plot(D[1750,:])


plt.plot(D[:,1760])
AA=np.zeros_like(D)
for i in range(0,np.shape(AA)[1],1):
    AA[:,i]=D[:,50]

np.amin(D[:,120])

plt.plot(result1[:,590])
plt.plot(result3[:,590])

plt.plot(result1[:,500])


f1=[0]*1000
S=[0]*1000
for i in range(0,len(S),1):
    f1[i]=((2*i/len(S)-1)**2)
    S[i]=(2/3)*sqrt(1-(2*i/len(S)-1)**2)*(2*(2*i/len(S)-1)**2+1)
plt.plot(S)
plt.plot(app)

plt.plot(f)
plt.plot(ff)

plt.plot(f1)
plt.plot(result1)

'''


'''for j in range (M-1,-1,-1):
    S=C[:,j]
    for i in range(0,len(S),1):
        if S[i]==np.amax(S):
            print(i)
S=D[:,]

plt.plot(f)
ff=f[:-int(len(f)/10)]


plt.plot(D[:,1250])
plt.plot(result[:,220])
plt.plot(Ndif)   

plt.plot(D[:,70])

plt.plot(S)=D[:,220])


'''

    
'''
def Gegenberg_abel(S,k):
    k=7  
    hi=np.zeros((k+1,k+1))
    for j in range(0,k+1,1):
        for i in range(0,j+1,1):
            summ=0
            for l in range(j-i,j+1,1):
                summ=summ+(((-1)**(l+i-j))/(2*l+1))*spec.binom(j,l)*spec.binom(l,(j-l))
            print(i,j,summ)
            hi[i,j]=summ
        
    eps=np.zeros((k+1,k+1))
    eps[0,0]=1
    for j in range(1,k+1,1):
        eps[j,j]=alpha_from_Gege(j,j)/hi[j,j]
    for j in range(0,k+1,1):
        for l in range(1,j+1,1):
            summa1=0
            for n in range(j-l+1,j+1,1):
                summa1=summa1+hi[j-l,n]*eps[n,j]
            eps[j-l,j]=(1/(hi[j-l,j-l]))*(alpha_from_Gege(j-l,j)-summa1)
    
    gamma=[0]*(k+1)
    for l in range(0,k+1,1):
        for j in range(l,k+1,1):
            gamma[l]=gamma[l]+eps[l,j]*B[j]
    
    result=[0]*len(S)
    for R in range(0,len(S),1):
        for l in range(0,k+1,1):
            result[R]=result[R]+gamma[l]*((2*R/len(S)-1)**(2*l))
    plt.plot(result)
    return(eps)
'''

'''

def Gegenberg_error(S,approx,k):
        deltagamma2=[0]*(k+1)
        epsilon=np.zeros((k+1,k+1))
        deltaf=0
        R=0
        for tt in range(0,len(S),1):
            R=R+(S[tt]-approx[tt])**2
                    
        for l in range(0,k+1,1):
            for i in range(l,k+1,1):
                
                summa2=0
                for n in range(0,l+1,1):
                    summa2=summa2+spec.binom(l,n)*spec.binom(l-n,0)*((-1)**(l-n))/(l-n+0.5) 
                summa3=0
                for tt in range(l+1,k+1,1):
                    summa4=0
                    for n in range(0,tt+1,1):
                        summa4=summa4+spec.binom(tt,n)*spec.binom(tt-n,tt-l)*((-1)**(2*tt-n-l))/(tt-n+0.5)
                summa3=summa3+epsilon[tt,i]*summa4
                epsilon[l,i]=(alpha_from_Gege(l,i,k)-summa3)/summa2
                
                deltagamma2[l]=deltagamma2[l]+((epsilon[l,i])**2)*((4*i+3)/(2*(2*i+1)*(2*i+2)))*R/(len(S)-k-1)
        for l in range(0,k+1,1):                   
            deltaf=deltaf+sqrt( ((2*R/len(S)-1)**(2*l))*deltagamma2[l])
        deltaf=sqrt(deltaf)
        return(deltaf)
'''
