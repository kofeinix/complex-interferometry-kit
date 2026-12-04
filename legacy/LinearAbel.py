# -*- coding: utf-8 -*-
"""
Created on Sun Dec  2 15:48:40 2018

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
from numba import jit, njit
import os

@jit(nopython=True)
def linear_consideration(S,f,Nmin,Nmax):
    for i in range ((Nmax-Nmin)-1,-1,-1):    
        summa=0
        for k in range (i+1,(Nmax-Nmin),1):
            summa=summa+2*(sqrt((1+k)**2-(i)**2)-sqrt(k**2-(i)**2))*f[k]
        f[i]=(1/(2*(sqrt((i+1)**2-(i)**2)-sqrt((i)**2-(i)**2))))*((Nmax-Nmin)*S[i]-summa)
    return(f)

@jit(nopython=True)    
def linear_consideration_mod(S,f,Nmin,Nmax):
    for i in range ((Nmax-Nmin)-1,-1,-1):    
        summa=0
        for k in range (i+1,(Nmax-Nmin),1):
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