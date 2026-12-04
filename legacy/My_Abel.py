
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

import LinearAbel as LA
import UsefulMini as um
import MyGegen as MG
def calculus_abel_right(D,NmaxGiven,N,M,method):
    result=np.zeros((N,M))
    for qwe in range(M-1,350,-1):
        S=D[:,qwe]
        
        for pp in range(0,len(S),1):
            if S[pp]==np.amax(S):
                Nmin=pp
        
        if NmaxGiven==-1:
            Nmax=len(S)-1000
            for dd in range(Nmin,len(S),1):
                if S[dd]<0.1*S[Nmin]:
                    Nmax=dd
                    break
        else:
            Nmax=NmaxGiven
            
        if ((Nmax-Nmin)>int(N/2)):
            Nmax=int(N/2)+Nmin-1
            
        if method==1:
            S=D[Nmin:Nmax:1,qwe]
            f = [None] *(int((Nmax-Nmin)))
            f=LA.linear_consideration(S,f,Nmin,Nmax)
            f=um.density(f,(Nmax-Nmin)*6/10000)
            
            ff=np.zeros_like(f)
            ff[:-int(len(f)/10)]=f[:-int(len(f)/10)]
            try:            
                result[int(N/2):((Nmax-Nmin)+int(N/2)):1,qwe]=ff
                result[(int(N/2)-(Nmax-Nmin)):int(N/2):1,qwe]=ff[::-1]
            except:
                break
            
        if method==2:  
            S=D[Nmin:Nmax:1,qwe]
            f = [None] *(int((Nmax-Nmin)))
            f=LA.linear_consideration_mod(S,f,Nmin,Nmax) 
            f=um.density(f,(Nmax-Nmin)*6/10000)
            ff=np.zeros_like(f)
            ff[:-int(len(f)/10)]=f[:-int(len(f)/10)]
            try:
                result[int(N/2):((Nmax-Nmin)+int(N/2)):1,qwe]=ff
                result[(int(N/2)-(Nmax-Nmin)):int(N/2):1,qwe]=ff[::-1]
            except:
                break
        if method==3:
            if ((2*Nmin-Nmax)>0):
                S=S[(Nmin-(Nmax-Nmin)):((Nmax-Nmin)+Nmin)]
                f = [None] *(int((Nmax-Nmin)))
                ff=np.zeros_like(f)
                try:
                    Bapp,app=MG.Gegenberg_approx(S,20)
                    f=MG.Gegenberg_abel(Bapp,S,20)
                    f=um.density(f,(Nmax-Nmin)*6/10000)  
                    ff[int(len(f)/10):-int(len(f)/10)]=f[int(len(f)/10):-int(len(f)/10)]
                    result[(int(N/2)-(Nmax-Nmin)):((Nmax-Nmin)+int(N/2)):1,qwe]=ff
                #err=Gegenberg_error(app,f,S,10)
                except:
                    print('error')
                    break
                
            else:
                S=S[0:(2*Nmin)]
                f = [None] *(int(2*Nmin))
                ff=np.zeros_like(f)                
                try:
                    Bapp,app=MG.Gegenberg_approx(S,20)
                    f=MG.Gegenberg_abel(Bapp,S,20)
                    f=um.density(f,(Nmin)*6/10000)
                    ff[int(len(f)/10):-int(len(f)/10)]=f[int(len(f)/10):-int(len(f)/10)]                    
                    result[(int(N/2)-Nmin):(Nmin+int(N/2)):1,qwe]=ff
                #err=Gegenberg_error(app,f,S,10)
                except:
                    print('error')
                    break
        print(qwe)
        #result[Nmin:Nmax:1,qwe]=f
        #result[(2*Nmin-Nmax):Nmin:1,qwe]=f[::-1]

    return(result)


def calculus_abel_left(D,NmaxGiven,N,M,method):
    result=np.zeros((N,M))
    for qwe in range(M-1,-1,350):
        print(qwe)
        S=D[:,600]
        for pp in range(0,len(S),1):
            if S[pp]==np.amax(S):
                Nmin=pp
                
        if NmaxGiven==-1:
            Nmax=10
            for dd in range(0,Nmin,1):
                if S[dd]>=0.4*S[Nmin]:
                    Nmax=dd
                    break
        else:
            Nmax=NmaxGiven
            

        f = [None] *(int((Nmin-Nmax)))
        if method==1:
            S=D[Nmax:Nmin:1,qwe]
            S=S[::-1]

            f=LA.linear_consideration(S,f,Nmax,Nmin)
            f=um.density(f,(Nmin-Nmax)*6/10000)
            try:
                result[(int(N/2)-(Nmin-Nmax)):int(N/2):1,qwe]=f[::-1]
                result[int(N/2):(int(N/2)+(Nmin-Nmax)):1,qwe]=f
            except:
                print('process ended with error on',qwe,'line')
                break
            
        if method==2:  
            S=D[Nmax:Nmin:1,qwe]
            f=LA.linear_consideration_mod(S,f,Nmax,Nmin) 
            f=um.density(f,(Nmin-Nmax)*6/10000)
            try:
                result[(int(N/2)-(Nmin-Nmax)):int(N/2):1,qwe]=f[::-1]
                result[int(N/2):(int(N/2)+(Nmin-Nmax)):1,qwe]=f
            except:
                print('process ended with error on',qwe,'line')
                break
 
    return(result)


    