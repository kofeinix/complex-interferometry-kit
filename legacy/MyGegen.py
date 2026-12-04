# -*- coding: utf-8 -*-
"""
Created on Sun Dec  2 15:47:04 2018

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
import UsefulMini as um

def alpha_from_Gege(p,m,k):
    alpha=np.zeros((k+1,k+1))
    for j in range(0,k+1,1):
        for n in range(0,j+1,1):
            alpha[n,j]=((-1/2)**(j-n))*(um.doublefactorial(2*(j+n)+1))/((math.factorial(2*n))*(math.factorial(j-n)))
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