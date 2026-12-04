# -*- coding: utf-8 -*-
"""
Created on Tue Dec 11 16:13:48 2018

@author: Юрий
"""
#%matplotlib inline
import math
from math import sqrt, pi, log, cos, sin, exp
import numpy as np
import matplotlib.pyplot as plt 
import matplotlib.cm as cm 
import matplotlib.axes as ax
import cv2
import scipy.special as spec
import scipy.integrate as integrate
import random
import My_Colormaps
import Post_IDEA as PI
import UsefulMini as um
import Anglefft 
from scipy.interpolate import UnivariateSpline
import pyfftw
import multiprocessing
from scipy.ndimage.filters import gaussian_filter1d
import statistics
from scipy.stats import norm
#import sklearn.metrics
from PIL import ImageDraw, Image
from skimage import io
import scipy
import matplotlib
import pylab as pl
from scipy.interpolate import CubicSpline
Shift=0

def gaussian(x,x0,sigma):
  return (1/sqrt(2*pi)) * (1/sigma) * np.exp(-np.power((x - x0)/sigma, 2.)/2.)


def linear_field(phi,delta):
    M,N=np.shape(phi)
    B=np.zeros_like(phi)
    for i in range(0,M,1):
        for j in range(0,N,1):
            B[i,j]=((1.7*10**3)*(phi[i,j]/delta[i,j])/(808e-7) )/(10**6)       
    return B

def gaussian(x, mu, sig):
    return 1./(np.sqrt(2.*np.pi)*sig)*np.exp(-np.power((x - mu)/sig, 2.)/2)

def findS(angle,xstart,xfinish):
    S=np.zeros_like(angle)
    N,M=angle.shape
    Sright=np.zeros_like(angle)
    Sleft=np.zeros_like(angle)
    X=np.arange(len(S))
    for qwe in range(xstart,xfinish,-1):
        try:
            print(qwe)
            S[:,qwe]=angle[:,qwe]
            for pp in range(0,len(S),1):
                if S[pp,qwe]==np.amax(S[:,qwe]):
                    Nbiggest=pp
           
            for pp in range(0,len(S),1):
                if S[pp,qwe]==np.amin(S[:,qwe]):
                    Nminest=pp
            dy=np.diff(S[:,qwe],1)
            dx=np.diff(X,1)
            yfirst=dy/dx
            maxvalue=0 
            for pp in range(Nminest,Nbiggest,1):
                if yfirst[pp]>maxvalue:
                    Nmiddle=pp
                    maxvalue=yfirst[pp]         
            beta=S[Nmiddle,qwe]-maxvalue*Nmiddle
            if S[Nmiddle,qwe]>0:
                for pp in range(Nbiggest+20,len(S),1):
                    if abs(S[pp,qwe])<0.0001:
                        Nmin1=pp
                        break
    
    
                Sright[Nmiddle:Nmin1,qwe]=S[Nmiddle:Nmin1,qwe]
                for pp in range (Nmiddle,-1,-1):
                    Sright[pp,qwe]=maxvalue*pp+beta
                    if Sright[pp,qwe]<0:
                        pzero=pp+1
                        break
                temp=Sright[pzero,qwe]
                for pp in range (pzero,N,1):
                    Sright[pp,qwe]=Sright[pp,qwe]-temp
        
                if (pzero-(Nmin1-pzero))>0:
                    Sright[pzero-(Nmin1-pzero)+1:pzero+1,qwe]=-1*Sright[pzero:Nmin1,qwe][::-1]
                else:
                    Sright[0:pzero+1,qwe]=-1*Sright[pzero:2*pzero+1,qwe][::-1]
                                        
                for i in range(0,len(S),1):
                    if i!=pzero:
                        Sright[i,qwe]=-Sright[i,qwe]/((pzero-i)/abs(Nmin1-Nmiddle))
                Sright[pzero,qwe]=(Sright[pzero-1,qwe]+Sright[pzero+1,qwe])/2 
            
                for pp in range(Nmiddle-50,0,-1):
                    if abs(S[pp,qwe])<0.0001:
                        Nmin2=pp
                        break 
     
                Sleft[Nmin2:Nmiddle,qwe]=S[Nmin2:Nmiddle,qwe]
                for pp in range(Nmiddle,Nminest,-1):
                    if S[pp,qwe]>0 and S[pp-1,qwe]<0:
                        Nzeroleft=pp
                        break
                temp=Sleft[Nzeroleft,qwe]
                for pp in range(0,Nzeroleft+1,1):        
                    Sleft[pp,qwe]=Sleft[pp,qwe]-temp
                if (Nzeroleft+(Nzeroleft-Nmin2))<N:
                    Sleft[Nzeroleft:Nzeroleft+(Nzeroleft-Nmin2),qwe]=-1*Sleft[Nmin2+1:Nzeroleft+1,qwe][::-1]
                else:
                    Sleft[Nzeroleft:N,qwe]=-1*Sleft[2*Nzeroleft-N+1:Nzeroleft+1,qwe][::-1]                    
          
                for i in range(0,len(S),1):
                    if i!=Nzeroleft:
                        Sleft[i,qwe]=-Sleft[i,qwe]/((Nzeroleft-i)/abs(Nmin2-Nmiddle))
                Sleft[Nzeroleft,qwe]=(Sleft[Nzeroleft-1,qwe]+Sleft[Nzeroleft+1,qwe])/2
                S[:,qwe]=(Sleft[:,qwe]+Sright[:,qwe])/2
        
                S[:,qwe]=np.roll(S[:,qwe],int(N/2)-pzero)
                Sleft[:,qwe]=np.roll(Sleft[:,qwe],int(N/2)-pzero) 
                Sright[:,qwe]=np.roll(Sright[:,qwe],int(N/2)-pzero) 
                resultrad[qwe]=abs(Nmin2-Nmiddle)

                
            else:
                for pp in range(Nmiddle+100,len(S),1):
                    if abs(S[pp,qwe])<0.0001:
                        Nmin1=pp
                        break

                Sright[Nmiddle:Nmin1,qwe]=S[Nmiddle:Nmin1,qwe]
                for pp in range (Nmiddle,Nbiggest,1):
                    if S[pp,qwe]>0 and S[pp-1,qwe]<0:
                        Nzeroleft=pp
                        break
                temp=Sright[Nzeroleft,qwe]
                
                for pp in range(Nzeroleft,Nmin1,1):        
                    Sright[pp,qwe]=Sright[pp,qwe]-temp
                if (Nzeroleft-(Nmin1-Nzeroleft))>0:
                    Sright[Nzeroleft-(Nmin1-Nzeroleft):Nzeroleft,qwe]=-1*Sright[Nzeroleft+1:Nmin1+1,qwe][::-1]
                else:
                    Sright[0:Nzeroleft,qwe]=-1*Sright[Nzeroleft+1:2*Nzeroleft+1,qwe][::-1]
                    
                
                for i in range(0,len(S),1):
                    if i!=Nzeroleft:
                        Sright[i,qwe]=-Sright[i,qwe]/((Nzeroleft-i)/abs(Nmiddle-Nmin1))
                Sright[Nzeroleft,qwe]=(Sright[Nzeroleft-1,qwe]+Sright[Nzeroleft+1,qwe])/2                       
                    
       
                

                for pp in range(Nmiddle-50,0,-1):
                    if abs(S[pp,qwe])<0.0001:
                        Nmin2=pp
                        break 
     
                Sleft[Nmin2:Nmiddle,qwe]=S[Nmin2:Nmiddle,qwe]
                
                
                for pp in range(Nmiddle,Nbiggest,1):
                    Sleft[pp,qwe]=maxvalue*pp+beta
                    if Sleft[pp,qwe]>0:
                        pzero=pp+1
                        break        
                temp=Sleft[Nzeroleft,qwe]
                
                for pp in range(0,Nzeroleft+1,1):        
                    Sleft[pp,qwe]=Sleft[pp,qwe]-temp
                    
                if (Nzeroleft+(Nzeroleft-Nmin2))<N:
                    Sleft[Nzeroleft:Nzeroleft+(Nzeroleft-Nmin2),qwe]=-1*Sleft[Nmin2+1:Nzeroleft+1,qwe][::-1]
                else:
                    Sleft[Nzeroleft:N,qwe]=-1*Sleft[2*Nzeroleft-N+1:Nzeroleft+1,qwe][::-1]
                    
          
                for i in range(0,len(S),1):
                    if i!=Nzeroleft:
                        Sleft[i,qwe]=-Sleft[i,qwe]/((Nzeroleft-i)/(abs(Nmiddle-Nmin2)))
                Sleft[Nzeroleft,qwe]=(Sleft[Nzeroleft-1,qwe]+Sleft[Nzeroleft+1,qwe])/2
                
                S[:,qwe]=(Sleft[:,qwe]+Sright[:,qwe])/2
                S[:,qwe]=np.roll(S[:,qwe],int(N/2)-pzero) 
                Sleft[:,qwe]=np.roll(Sleft[:,qwe],int(N/2)-pzero) 
                Sright[:,qwe]=np.roll(Sright[:,qwe],int(N/2)-pzero)
                resultrad[qwe]=abs(Nmin2-Nmiddle)
                
        except:
            print('this qwe is bad')
            pass
    return(S,Sleft,Sright,resultrad)
    
def findSeasy(angle1,xstart,xfinish):

    S=np.zeros_like(angle1)
    S1=np.zeros_like(angle1)
    N,M=angle1.shape
    Sright=np.zeros_like(angle1)
    Sleft=np.zeros_like(angle1)
    X=np.zeros(len(S))
    AngleAxis=list()
    MinListap=list()
    MaxListap=list()
    
    Sleft1=np.zeros_like(Sleft)
    Sright1=np.zeros_like(Sright)

    for qwe in range(xstart,xfinish,-1):
        try:
            S[50:len(S)-50,qwe]=angle1[50:len(S)-50,qwe]
            for pp in range(0,len(S),1):
                if S[pp,qwe]==np.amax(S[:,qwe]):
                    Nbiggest=pp
           
            for pp in range(0,len(S),1):
                if S[pp,qwe]==np.amin(S[:,qwe]):
                    Nminest=pp
            '''       
            DiffSign=(abs(S[Nbiggest,qwe])-abs(S[Nminest,qwe]))
            S[:,qwe]=S[:,qwe]-DiffSign/2
            '''
            mmm=0
            X=np.zeros(len(S))
            
            for pp in range(min(Nminest,Nbiggest),max(Nminest,Nbiggest),1):
                if (S[pp,qwe]<=0 and S[pp+1,qwe]>0) or (S[pp,qwe]>=0 and S[pp+1,qwe]<0):
                    X[mmm]=pp
                    mmm=mmm+1
                    
            Nmiddle=int(X[0])
            AngleAxis.append(Nmiddle)
            print(qwe,Nmiddle)
            '''
            confirmiddle=0   
            if qwe<xstart:
                for j in range(0,mmm,1):
                    print('last axis=',AngleAxis[-1],'current=',X[j])
                    if abs(AngleAxis[-1]-X[j])<15:
                        Nmiddle=int(X[j])
                        AngleAxis.append(Nmiddle)
                        confirmiddle=1
                        print('ok')
                        break
                if (confirmiddle==0):
                    Nmiddle=600
                    AngleAxis.append(Nmiddle)
                    print('Back to centre')
                    
            if qwe==xstart:
                #print('startX=',890)
                Nmiddle=int(X[0])
                #Nmiddle=880
                AngleAxis.append(Nmiddle)
            '''
            S[:,qwe]=S[:,qwe]-S[Nmiddle,qwe]
            #S[:,qwe]=np.roll(S[:,qwe],6)
                        
            lll=0
            MinList=np.zeros(len(S))
            for pp in range(Nbiggest+20,len(S),1):
                if abs(S[pp,qwe])<0.0005:
                    MinList[lll]=pp
                    lll=lll+1
            '''
            confirmNmin1=0        
            if qwe<xstart:
                for j in range(0,lll,1):
                    print('last min=',MinListap[-1],'current=',MinList[j])
                    if abs(MinListap[-1]-MinList[j])<15:
                        Nmin1=int(MinList[j])
                        MinListap.append(Nmin1)
                        confirmNmin1=1
                        print('Nmin1-ok')
                        break
                if (confirmNmin1==0):
                    Nmin1=MinListap[-1]
                    MinListap.append(Nmin1)
                    print('Nmin1-not ok')
                
            if qwe==xstart:
                print('startNmin1=',MinList[0])
                Nmin1=int(MinList[0])
                MinListap.append(Nmin1)
            '''
            Nmin1=int(MinList[0]) #to del
            #Nmin1=1023
            
            Sright[Nmiddle:Nmin1,qwe]=S[Nmiddle:Nmin1,qwe]
            if 2*Nmiddle<len(S):
                Sright[1:Nmiddle+1,qwe]=Sright[Nmiddle:2*Nmiddle,qwe][::-1]            
            if 2*Nmiddle>=len(S):
                Sright[2*Nmiddle-len(S)+1:Nmiddle+1,qwe]=Sright[Nmiddle:len(S),qwe][::-1]   
                 
            for i in range(0,len(S),1):
                if i!=Nmiddle:
                    Sright1[i,qwe]=Sright[i,qwe]/abs((Nmiddle-i)/(Nmin1-Nmiddle))
            Sright1[Nmiddle,qwe]=(Sright1[Nmiddle-1,qwe]+Sright1[Nmiddle+1,qwe])/2 
            #Sright[Nmiddle-20:Nmiddle+20,qwe]=gaussian_filter1d(Sright[Nmiddle-20:Nmiddle+20,qwe],sigma=10)
            
            llll=0
            MaxList=np.zeros(len(S))
            for pp in range(Nminest-20,0,-1):
                if abs(S[pp,qwe])<0.001:
                    MaxList[llll]=pp
                    llll=llll+1
            '''
            confirmNmin2=0       
            if qwe<xstart:
                for j in range(0,llll,1):
                    print('last max=',MaxListap[-1],'current=',MaxList[j])
                    if abs(MaxListap[-1]-MaxList[j])<15:
                        Nmin2=int(MaxList[j])
                        MaxListap.append(Nmin2)
                        confirmNmin2=1
                        print('Nmin2-ok')
                        break
                if (confirmNmin2==0):
                    Nmin2=MaxListap[-1]
                    MaxListap.append(Nmin2)
                    print('Nmin2-not ok')


            if qwe==xstart:
                print('startNmin2=',MaxList[0])
                Nmin2=int(MaxList[0])
                MaxListap.append(Nmin2)
            '''
            Nmin2=int(MaxList[0])
            

            Sleft[Nmin2:Nmiddle,qwe]=-S[Nmin2:Nmiddle,qwe]
            if Nmiddle+(Nmiddle-Nmin2)<len(S):
                Sleft[Nmiddle:Nmiddle+(Nmiddle-Nmin2),qwe]=Sleft[Nmin2+1:Nmiddle+1,qwe][::-1]   
            if Nmiddle+(Nmiddle-Nmin2)>len(S):
                Sleft[Nmiddle:len(S),qwe]=Sleft[Nmiddle-(len(S)-Nmiddle)+1:Nmiddle+1,qwe][::-1]   

            for i in range(0,len(S),1):
                if i!=Nmiddle:
                    Sleft1[i,qwe]=Sleft[i,qwe]/abs((Nmiddle-i)/abs(Nmin2-Nmiddle))
            Sleft1[Nmiddle,qwe]=(Sleft1[Nmiddle-1,qwe]+Sleft1[Nmiddle+1,qwe])/2
            Sleft[Nmiddle-20:Nmiddle+20,qwe]=gaussian_filter1d(Sleft[Nmiddle-20:Nmiddle+20,qwe],sigma=10)
            Sleft1[:,qwe]=np.roll(Sleft1[:,qwe],int(len(S)/2)-Nmiddle) 
            Sright1[:,qwe]=np.roll(Sright1[:,qwe],int(len(S)/2)-Nmiddle)
            S1[:,qwe]=(Sleft1[:,qwe]+Sright1[:,qwe])/2
            
        except:
            print('this qwe is bad')
            pass
    return(S1,Sleft,Sleft1,Sright,Sright1 ,MinListap,MaxListap,AngleAxis)

def findSknownaxis(angle1,xstart,xfinish,axis):
    
    Nmiddle=axis
    S=np.zeros_like(angle1)
    S1=np.zeros_like(angle1)
    N,M=angle1.shape
    Sright=np.zeros_like(angle1)
    Sleft=np.zeros_like(angle1)
    MinListap=list()
    MaxListap=list()
    
    Sleft1=np.zeros_like(Sleft)
    Sright1=np.zeros_like(Sright)

    for qwe in range(xstart,xfinish,-1):
        try:
            print(qwe)
            S[50:len(S)-50,qwe]=angle1[50:len(S)-50,qwe]
            for pp in range(0,len(S),1):
                if S[pp,qwe]==np.amax(S[:,qwe]):
                    Nbiggest=pp
           
            for pp in range(0,len(S),1):
                if S[pp,qwe]==np.amin(S[:,qwe]):
                    Nminest=pp
                                            
            S[:,qwe]=S[:,qwe]-S[Nmiddle,qwe]
            #S[:,qwe]=np.roll(S[:,qwe],6)
                        
            lll=0
            MinList=np.zeros(len(S))
            for pp in range(Nbiggest+20,len(S),1):
                if abs(S[pp,qwe])<0.0005:
                    MinList[lll]=pp
                    lll=lll+1
            
            confirmNmin1=0        
            if qwe<xstart:
                for j in range(0,lll,1):
                    #print('last min=',MinListap[-1],'current=',MinList[j])
                    if abs(MinListap[-1]-MinList[j])<15:
                        Nmin1=int(MinList[j])
                        MinListap.append(Nmin1)
                        confirmNmin1=1
                        #print('Nmin1-ok')
                        break
                if (confirmNmin1==0):
                    Nmin1=MinListap[-1]
                    MinListap.append(Nmin1)
                    #print('Nmin1-not ok')
                
            if qwe==xstart:
                #print('startNmin1=',MinList[0])
                Nmin1=int(MinList[0])
                MinListap.append(Nmin1)

            #Nmin1=1023
            
            Sright[Nmiddle:Nmin1,qwe]=S[Nmiddle:Nmin1,qwe]
            if 2*Nmiddle<len(S):
                Sright[1:Nmiddle+1,qwe]=Sright[Nmiddle:2*Nmiddle,qwe][::-1]            
            if 2*Nmiddle>=len(S):
                Sright[2*Nmiddle-len(S)+1:Nmiddle+1,qwe]=Sright[Nmiddle:len(S),qwe][::-1]   
                 
            for i in range(0,len(S),1):
                if i!=Nmiddle:
                    Sright1[i,qwe]=Sright[i,qwe]/(abs(Nmiddle-i)/(Nmin1-Nmiddle))
            Sright1[Nmiddle,qwe]=(Sright1[Nmiddle-1,qwe]+Sright1[Nmiddle+1,qwe])/2 
            #Sright[Nmiddle-20:Nmiddle+20,qwe]=gaussian_filter1d(Sright[Nmiddle-20:Nmiddle+20,qwe],sigma=10)
            
            llll=0
            MaxList=np.zeros(len(S))
            for pp in range(Nminest-20,0,-1):
                if abs(S[pp,qwe])<0.001:
                    MaxList[llll]=pp
                    llll=llll+1
            
            confirmNmin2=0       
            if qwe<xstart:
                for j in range(0,llll,1):
                    #print('last max=',MaxListap[-1],'current=',MaxList[j])
                    if abs(MaxListap[-1]-MaxList[j])<15:
                        Nmin2=int(MaxList[j])
                        MaxListap.append(Nmin2)
                        confirmNmin2=1
                        #print('Nmin2-ok')
                        break
                if (confirmNmin2==0):
                    Nmin2=MaxListap[-1]
                    MaxListap.append(Nmin2)
                    #print('Nmin2-not ok')


            if qwe==xstart:
                #print('startNmin2=',MaxList[0])
                Nmin2=int(MaxList[0])
                MaxListap.append(Nmin2)


            Sleft[Nmin2+1:Nmiddle+1,qwe]=-S[Nmin2+1:Nmiddle+1,qwe]
            if Nmiddle+(Nmiddle-Nmin2)<len(S):
                Sleft[Nmiddle:Nmiddle+(Nmiddle-Nmin2),qwe]=Sleft[Nmin2+1:Nmiddle+1,qwe][::-1]   
            if Nmiddle+(Nmiddle-Nmin2)>len(S):
                Sleft[Nmiddle:len(S),qwe]=Sleft[Nmiddle-(len(S)-Nmiddle)+1:Nmiddle+1,qwe][::-1]   

            for i in range(0,len(S),1):
                if i!=Nmiddle:
                    Sleft1[i,qwe]=Sleft[i,qwe]/(abs(Nmiddle-i)/abs(Nmin2-Nmiddle))
            Sleft1[Nmiddle,qwe]=(Sleft1[Nmiddle-1,qwe]+Sleft1[Nmiddle+1,qwe])/2
            #Sleft[Nmiddle-20:Nmiddle+20,qwe]=gaussian_filter1d(Sleft[Nmiddle-20:Nmiddle+20,qwe],sigma=10)
            #Sleft1[:,qwe]=np.roll(Sleft1[:,qwe],int(len(S)/2)-Nmiddle) 
            #Sright1[:,qwe]=np.roll(Sright1[:,qwe],int(len(S)/2)-Nmiddle)
            S1[:,qwe]=(Sleft1[:,qwe]+Sright1[:,qwe])/2
            
        except:
            print('this qwe is bad')
            pass
    return(S1,Sleft,Sleft1,Sright,Sright1)

def findSknownaxis1(angle1,xstart,xfinish,axis,resultrad,ignoreborder, FuncShift, shift='No_Shift'):
    
    Nmiddle=axis
    S=np.zeros_like(angle1)
    S1=np.zeros_like(angle1)
    N,M=angle1.shape
    Sright=np.zeros_like(angle1)
    Sleft=np.zeros_like(angle1)    
    Sleft1=np.zeros_like(Sleft)
    Sright1=np.zeros_like(Sright)
    FuncShift=cv2.blur(FuncShift,(11,11))

    for qwe in range(xstart,xfinish,-1):
        try:
            print(qwe)
            S[1:len(S)-1,qwe]=angle1[1:len(S)-1,qwe]
            if shift=='Uniform_Shift':
                S[:,qwe]=S[:,qwe]-S[Nmiddle,qwe]
            if shift=='Phase_Shift':
                S[:,qwe]=S[:,qwe]-S[Nmiddle,qwe]*(PhFuncShiftase[:,qwe]/(FuncShift[Nmiddle,qwe]))**16
                print('phase_shifting...')
                
            if shift=='Gauss_Shift':
                x=np.arange(N)
                Gaus=gaussian(x, int(N/2), 5)
                S[:,qwe]=S[:,qwe]-S[Nmiddle,qwe]*(Gaus[:]/(Gaus[Nmiddle]))
                print('phase_shifting...')
                
            if shift=='Smooth_Rectangle':
                x=np.arange(N)
                a=10
                rectangle=np.zeros_like(x)
                rectangle[Nmiddle-a:Nmiddle+a]=1
                Gaus=gaussian(x, int(N/2), 3)
                test=np.convolve(rectangle, Gaus, mode='same')
                S[:,qwe]=S[:,qwe]-S[Nmiddle,qwe]*(test[:]/(test[Nmiddle]))
                print('phase_shifting...')
                
            if shift=='line_through_zero':
                a=10
                koeff_line1=(S[Nmiddle+a,qwe]-0)/a
                b_line1=0-koeff_line1*(Nmiddle)
                
                koeff_line2=(0-S[Nmiddle-a,qwe])/(a)
                b_line2=0-koeff_line2*(Nmiddle)  
                
                S[Nmiddle-a:Nmiddle+a,qwe]=0
                for i_line in range(0,a,1):
                    S[Nmiddle+i_line,qwe]=koeff_line1*(Nmiddle+i_line)+b_line1
                for i_line in range(-a,0,1):
                    S[Nmiddle+i_line,qwe]=koeff_line2*(Nmiddle+i_line)+b_line2
                    
            if shift=='line_through_zero_tweak':
                S[512:,qwe]=-S[512:,qwe]
                a=10
                koeff_line1=(S[Nmiddle+a,qwe]-0)/a
                b_line1=0-koeff_line1*(Nmiddle)
                
                koeff_line2=(0-S[Nmiddle-a,qwe])/(a)
                b_line2=0-koeff_line2*(Nmiddle)  
                
                S[Nmiddle-a:Nmiddle+a,qwe]=0
                for i_line in range(0,a,1):
                    S[Nmiddle+i_line,qwe]=koeff_line1*(Nmiddle+i_line)+b_line1
                for i_line in range(-a,0,1):
                    S[Nmiddle+i_line,qwe]=koeff_line2*(Nmiddle+i_line)+b_line2
                S[512:,qwe]=-S[512:,qwe]
            
            if shift=='exponential':
                print('exponential')
                Expon=np.zeros((1024,))
                coeffic=50
                for i in range(int(N/2),N,1):
                    Expon[i]=exp(-i/(N/2)*coeffic)
                Expon[1:513]=Expon[512:][::-1]
                Expon=Expon/Expon[Nmiddle]
                S[:,qwe]=S[:,qwe]-S[Nmiddle,qwe]*(Expon[:]/(Expon[Nmiddle]))
   

                            
            for i in range(N-1,Nmiddle,-1):
                if resultrad[i,qwe]==1:
                    Nmin1=i
                    break         
            
            if ignoreborder==True:
                Nmin1=1023
            
            Sright[Nmiddle:Nmin1,qwe]=-S[Nmiddle:Nmin1,qwe]
            if 2*Nmiddle<len(S):
                Sright[1:Nmiddle+1,qwe]=Sright[Nmiddle:2*Nmiddle,qwe][::-1]            
            if 2*Nmiddle>=len(S):
                Sright[2*Nmiddle-len(S)+1:Nmiddle+1,qwe]=Sright[Nmiddle:len(S),qwe][::-1]   
                 
            for i in range(0,len(S),1):
                if i!=Nmiddle:
                    Sright1[i,qwe]=Sright[i,qwe]/(abs(Nmiddle-i)/(Nmin1-Nmiddle))
            Sright1[Nmiddle,qwe]=(Sright1[Nmiddle-1,qwe]+Sright1[Nmiddle+1,qwe])/2 
            #Sright[Nmiddle-20:Nmiddle+20,qwe]=gaussian_filter1d(Sright[Nmiddle-20:Nmiddle+20,qwe],sigma=10)
            

            for i in range(0,Nmiddle,1):
                if resultrad[i,qwe]==1:
                    Nmin2=i
                    break
                
            if ignoreborder==True:
                Nmin2=1

            Sleft[Nmin2+1:Nmiddle+1,qwe]=S[Nmin2+1:Nmiddle+1,qwe]
            if Nmiddle+(Nmiddle-Nmin2)<len(S):
                Sleft[Nmiddle:Nmiddle+(Nmiddle-Nmin2),qwe]=Sleft[Nmin2+1:Nmiddle+1,qwe][::-1]   
            if Nmiddle+(Nmiddle-Nmin2)>len(S):
                Sleft[Nmiddle:len(S),qwe]=Sleft[Nmiddle-(len(S)-Nmiddle)+1:Nmiddle+1,qwe][::-1]  
                
            Sleft1norm=np.zeros_like(Sleft1)
            for i in range(0,len(S),1):
                Sleft1norm[i,qwe]=Sleft[i,qwe]*abs(Nmin2-Nmiddle)
            
            for i in range(0,len(S),1):
                if i!=Nmiddle:
                    Sleft1[i,qwe]=Sleft[i,qwe]/(abs(Nmiddle-i)/abs(Nmin2-Nmiddle))
            Sleft1[Nmiddle,qwe]=(Sleft1[Nmiddle-1,qwe]+Sleft1[Nmiddle+1,qwe])/2
            #Sleft[Nmiddle-20:Nmiddle+20,qwe]=gaussian_filter1d(Sleft[Nmiddle-20:Nmiddle+20,qwe],sigma=10)
            #Sleft1[:,qwe]=np.roll(Sleft1[:,qwe],int(len(S)/2)-Nmiddle) 
            #Sright1[:,qwe]=np.roll(Sright1[:,qwe],int(len(S)/2)-Nmiddle)
            S1[:,qwe]=(Sleft1[:,qwe]+Sright1[:,qwe])/2
            
        except:
            print('this qwe is bad')
            pass
    if shift=='line_through_zero_tweak':
        Sleft[512:,:]=-Sleft[512:,:]
        Sleft[512-6:513+6,:]=cv2.blur(Sleft[512-6:513+6,:],(9,9))
        Sleft[:,:]=cv2.blur(Sleft[:,:],(3,3))
        Sleft[:,:]=cv2.blur(Sleft[:,:],(3,3))
        Sleft[512:,:]=-Sleft[512:,:]
    return(S1,Sleft,Sleft1,Sright,Sright1,None)

def findSknownaxis_virt(angle1,xstart,xfinish,axis,resultrad,processing_dim, ignoreborder, FuncShift, shift='No_Shift' ):
    
    Nmiddle=axis
    S=np.zeros_like(angle1)
    S1=np.zeros_like(angle1)
    N,M=angle1.shape
    Sright=np.zeros_like(angle1)
    Sleft=np.zeros_like(angle1)    
    Sleft1=np.zeros_like(Sleft)
    Sright1=np.zeros_like(Sright)
    FuncShift=cv2.blur(FuncShift,(11,11))

    for qwe in range(xstart,xfinish,-1):
        try:
            print(qwe)
            S[1:len(S)-1,qwe]=angle1[1:len(S)-1,qwe]
            curve_interpolate=CubicSpline(np.arange(N), S[:,qwe])
            S_virt=curve_interpolate(511.5)
            
            
            
            if shift=='Uniform_Shift':
                S[:,qwe]=S[:,qwe]-S[Nmiddle,qwe]
            if shift=='Phase_Shift':
                S[:,qwe]=S[:,qwe]-S[Nmiddle,qwe]*(PhFuncShiftase[:,qwe]/(FuncShift[Nmiddle,qwe]))**16
                print('phase_shifting...')
                
            if shift=='Gauss_Shift':
                x=np.arange(N)
                Gaus=gaussian(x, int(N/2), 5)
                S[:,qwe]=S[:,qwe]-S[Nmiddle,qwe]*(Gaus[:]/(Gaus[Nmiddle]))
                print('phase_shifting...')
                
            if shift=='Smooth_Rectangle':
                x=np.arange(N)
                a=10
                rectangle=np.zeros_like(x)
                rectangle[Nmiddle-a:Nmiddle+a]=1
                Gaus=gaussian(x, int(N/2), 3)
                test=np.convolve(rectangle, Gaus, mode='same')
                S[:,qwe]=S[:,qwe]-S[Nmiddle,qwe]*(test[:]/(test[Nmiddle]))
                print('phase_shifting...')
                
            if shift=='line_through_zero':
                a=10
                koeff_line1=(S[Nmiddle+a,qwe]-0)/a
                b_line1=0-koeff_line1*(Nmiddle)
                
                koeff_line2=(0-S[Nmiddle-a,qwe])/(a)
                b_line2=0-koeff_line2*(Nmiddle)  
                
                S[Nmiddle-a:Nmiddle+a,qwe]=0
                for i_line in range(0,a,1):
                    S[Nmiddle+i_line,qwe]=koeff_line1*(Nmiddle+i_line)+b_line1
                for i_line in range(-a,0,1):
                    S[Nmiddle+i_line,qwe]=koeff_line2*(Nmiddle+i_line)+b_line2
                    
            if shift=='line_through_zero_tweak':
                S[512:,qwe]=-S[512:,qwe]
                a=10
                koeff_line1=(S[Nmiddle+a,qwe]-0)/a
                b_line1=0-koeff_line1*(Nmiddle)
                
                koeff_line2=(0-S[Nmiddle-a,qwe])/(a)
                b_line2=0-koeff_line2*(Nmiddle)  
                
                S[Nmiddle-a:Nmiddle+a,qwe]=0
                for i_line in range(0,a,1):
                    S[Nmiddle+i_line,qwe]=koeff_line1*(Nmiddle+i_line)+b_line1
                for i_line in range(-a,0,1):
                    S[Nmiddle+i_line,qwe]=koeff_line2*(Nmiddle+i_line)+b_line2
                S[512:,qwe]=-S[512:,qwe]
            
            if shift=='exponential':
                print('exponential')
                if processing_dim==1024:
                    Expon=np.zeros((1024,))
                    coeffic=50
                    for i in range(int(N/2),N,1):
                        Expon[i]=exp(-i/(511.5)*coeffic)
                    Expon_virt=exp(-coeffic)
                    Expon[0:512]=Expon[512:][::-1]
                    Expon=Expon/Expon_virt
                    S[:,qwe]=S[:,qwe]-S[Nmiddle,qwe]*(Expon[:])
                if processing_dim==1023:
                    Expon=np.zeros((1023,))
                    coeffic=50
                    for i in range(int(N/2),N,1):
                        Expon[i]=exp(-i/(511)*coeffic)
                    Expon_max=Expon[511]
                    Expon[0:512]=Expon[511:][::-1]
                    Expon=Expon/Expon_max
                    S[:,qwe]=S[:,qwe]-S[Nmiddle,qwe]*(Expon[:])

   

                            
            for i in range(N-1,Nmiddle,-1):
                if resultrad[i,qwe]==1:
                    Nmin1=i
                    break         
            
            if ignoreborder==True:
                Nmin1=1022
            
            Sright[Nmiddle:Nmin1,qwe]=-S[Nmiddle:Nmin1,qwe]
            if 2*Nmiddle<len(S):
                Sright[1:Nmiddle+1,qwe]=Sright[Nmiddle:2*Nmiddle,qwe][::-1]            
            if 2*Nmiddle>=len(S):
                Sright[2*Nmiddle-len(S):Nmiddle,qwe]=Sright[Nmiddle:len(S),qwe][::-1]   
            
            if processing_dim==1024:
                for i in range(0,len(S),1):
                        Sright1[i,qwe]=Sright[i,qwe]/(abs(511.5-i)/(Nmin1-511))
                        
            if processing_dim==1023:
                for i in range(0,len(S),1):
                        Sright1[i,qwe]=Sright[i,qwe]/(abs(511-i)/(Nmin1-511))
                Sright1[511,qwe]=Sright1[512,qwe]  

            #Sright1[Nmiddle,qwe]=(Sright1[Nmiddle-1,qwe]+Sright1[Nmiddle+1,qwe])/2 
            #Sright[Nmiddle-20:Nmiddle+20,qwe]=gaussian_filter1d(Sright[Nmiddle-20:Nmiddle+20,qwe],sigma=10)
            

            for i in range(0,Nmiddle,1):
                if resultrad[i,qwe]==1:
                    Nmin2=i
                    break
                
            if ignoreborder==True:
                Nmin2=1
                
                
            Sleft[Nmin2:Nmiddle,qwe]=S[Nmin2:Nmiddle,qwe]
            
            if processing_dim==1024:
                if Nmiddle+(Nmiddle-Nmin2)<len(S):
                    Sleft[Nmiddle:Nmiddle+(Nmiddle-Nmin2),qwe]=Sleft[Nmin2:Nmiddle,qwe][::-1]   
                if Nmiddle+(Nmiddle-Nmin2)>len(S):
                    Sleft[Nmiddle:len(S),qwe]=Sleft[Nmiddle-(len(S)-Nmiddle):Nmiddle,qwe][::-1]  
                                
                for i in range(0,len(S),1):
                    Sleft1[i,qwe]=Sleft[i,qwe]/(abs(511.5-i)/abs(Nmin2-511.5))
                    
            if processing_dim==1023:
                if Nmiddle+(Nmiddle-Nmin2)<len(S):
                    Sleft[Nmiddle:Nmiddle+(Nmiddle-Nmin2),qwe]=Sleft[Nmin2+1:Nmiddle+1,qwe][::-1]   
                if Nmiddle+(Nmiddle-Nmin2)>len(S):
                    Sleft[Nmiddle:len(S),qwe]=Sleft[Nmiddle-(len(S)-Nmiddle):Nmiddle,qwe][::-1]  
                                
                for i in range(0,len(S),1):
                    Sleft1[i,qwe]=Sleft[i,qwe]/(abs(511-i)/abs(Nmin2-511))
                Sleft1[511,qwe]=Sleft1[512,qwe]
            S1[:,qwe]=(Sleft1[:,qwe]+Sright1[:,qwe])/2
            
        except:
            print('this qwe is bad')
            pass
    if shift=='line_through_zero_tweak':
        Sleft[512:,:]=-Sleft[512:,:]
        Sleft[512-6:513+6,:]=cv2.blur(Sleft[512-6:513+6,:],(9,9))
        Sleft[:,:]=cv2.blur(Sleft[:,:],(3,3))
        Sleft[:,:]=cv2.blur(Sleft[:,:],(3,3))
        Sleft[512:,:]=-Sleft[512:,:]
    return(S1,Sleft,Sleft1,Sright,Sright1,None)


def findSeasyUpDown(angle1,xstart,xfinish,Nmiddle,resultrad):
    S=np.zeros_like(angle1)
    S1=np.zeros_like(angle1)
    N,M=angle1.shape
    Sright=np.zeros_like(angle1)
    Sleft=np.zeros_like(angle1)
    UpDown=list()
    
    Sleft1=np.zeros_like(Sleft)
    Sright1=np.zeros_like(Sright)
    
    for qwe in range(xstart,xfinish,-1):
        try:
            #print(qwe)
            S[50:len(S)-50,qwe]=angle1[50:len(S)-50,qwe]
            '''       
            DiffSign=(abs(S[Nbiggest,qwe])-abs(S[Nminest,qwe]))
            S[:,qwe]=S[:,qwe]-DiffSign/2
            '''      
            UpDown.append(S[Nmiddle,qwe])
            S[:,qwe]=S[:,qwe]-S[Nmiddle,qwe]
            
            #S[:,qwe]=np.roll(S[:,qwe],6)
            for i in range(N-1,Nmiddle,-1):
                if resultrad[i,qwe]==1:
                    Nmin1=i
                    break
    
            Sright[Nmiddle:Nmin1,qwe]=S[Nmiddle:Nmin1,qwe]
            if 2*Nmiddle<len(S):
                Sright[1:Nmiddle+1,qwe]=Sright[Nmiddle:2*Nmiddle,qwe][::-1]            
            if 2*Nmiddle>=len(S):
                Sright[2*Nmiddle-len(S)+1:Nmiddle+1,qwe]=Sright[Nmiddle:len(S),qwe][::-1]   
                 
            for i in range(0,len(S),1):
                if i!=Nmiddle:
                    Sright1[i,qwe]=Sright[i,qwe]/abs((Nmiddle-i)/(Nmin1-Nmiddle))
            Sright1[Nmiddle,qwe]=(Sright1[Nmiddle-1,qwe]+Sright1[Nmiddle+1,qwe])/2 
            #Sright[Nmiddle-20:Nmiddle+20,qwe]=gaussian_filter1d(Sright[Nmiddle-20:Nmiddle+20,qwe],sigma=10)
            

            for i in range(0,Nmiddle,1):
                if resultrad[i,qwe]==1:
                    Nmin2=i
                    break
            
            Sleft[Nmin2:Nmiddle,qwe]=-S[Nmin2:Nmiddle,qwe]
            if Nmiddle+(Nmiddle-Nmin2)<len(S):
                Sleft[Nmiddle:Nmiddle+(Nmiddle-Nmin2),qwe]=Sleft[Nmin2+1:Nmiddle+1,qwe][::-1]   
            if Nmiddle+(Nmiddle-Nmin2)>len(S):
                Sleft[Nmiddle:len(S),qwe]=Sleft[Nmiddle-(len(S)-Nmiddle)+1:Nmiddle+1,qwe][::-1]   

            for i in range(0,len(S),1):
                if i!=Nmiddle:
                    Sleft1[i,qwe]=Sleft[i,qwe]/abs((Nmiddle-i)/abs(Nmin2-Nmiddle))
            Sleft1[Nmiddle,qwe]=(Sleft1[Nmiddle-1,qwe]+Sleft1[Nmiddle+1,qwe])/2
            #Sleft[Nmiddle-20:Nmiddle+20,qwe]=gaussian_filter1d(Sleft[Nmiddle-20:Nmiddle+20,qwe],sigma=10)
            Sleft1[:,qwe]=np.roll(Sleft1[:,qwe],int(len(S)/2)-Nmiddle) 
            Sright1[:,qwe]=np.roll(Sright1[:,qwe],int(len(S)/2)-Nmiddle)
            S1[:,qwe]=(Sleft1[:,qwe]+Sright1[:,qwe])/2
    
        except:
            print('this qwe is bad')
            pass
    return(S1,Sleft,Sleft1,Sright,Sright1,UpDown)


def PALS_routine(pathto,wherewastheplasma, howmuchnotsee, areNANs, xmin,xmax):
    A=PI.ReadIdeaFile(pathto+'58634_2_Phase.txt')
    A,_,_=A1.stretch_1024(A)
    A=np.roll(A,Shift,axis=0)
    #A=np.flipud(A)    
    um.save_image(A,pathto+'PhaseNoSym.png')
    um.show_new_image(A,1)
    
    if areNANs==True:
        left,right,upper,bottom=PI.findwheretocut(A)
        A=A[upper:bottom,left:right]
    
    A=A-np.mean(A[0:100,400:800])
    if np.mean(A[412:612,0:200])<-1:
        A=-A

    A=A*(A>0)
    A=(cv2.blur(A,(10,10)))
    A=(cv2.blur(A,(10,10)))
    
    
    Axis=list()
    Error=list()
    Error1=list()
    Error2=list()
    Error3=list()
    Error4=list()
    Error5=list()

    RealAxis=list()

    for qwe in range(xmin,xmax,1):
        S=A[:,qwe]
        pctmax=0.5*np.amax(S)
        for pp in range(0,len(S)-1,1):
            if ((S[pp]-pctmax)<0 and (S[pp+1]-pctmax)>0) or ((S[pp]-pctmax)>0 and (S[pp+1]-pctmax)<0):
                Nlft=pp
                break
        for pp in range(len(S)-2,Nlft+50,-1):
            if ((S[pp]-pctmax)<0 and (S[pp+1]-pctmax)>0) or ((S[pp]-pctmax)>0 and (S[pp+1]-pctmax)<0):
                Nrght=pp
                break

        Nmin=int((Nlft+Nrght)/2)
        #A[Nmin:Nmin+min(Nmin,np.shape(A)[0]-Nmin),qwe]=A[Nmin-min(Nmin,np.shape(A)[0]-Nmin):Nmin,qwe][::-1]
        #A[Nmin-min(Nmin,np.shape(A)[0]-Nmin):Nmin,qwe]=A[Nmin:Nmin+min(Nmin,np.shape(A)[0]-Nmin),qwe][::-1]
        Axis.append(Nmin)
        
    for qwe in range(xmin,xmax,1):
        S=A[:,qwe]        
        pcterror=0.7*np.amax(S)
        for pp in range(0,len(S)-1,1):
            if ((S[pp]-pctmax)<0 and (S[pp+1]-pctmax)>0) or ((S[pp]-pctmax)>0 and (S[pp+1]-pctmax)<0):
                Nlft=pp
                break
        for pp in range(len(S)-2,Nlft+50,-1):
            if ((S[pp]-pctmax)<0 and (S[pp+1]-pctmax)>0) or ((S[pp]-pctmax)>0 and (S[pp+1]-pctmax)<0):
                Nrght=pp
                break
        Nmin1=int((Nlft+Nrght)/2)
        Error1.append(Nmin1)
        #A[Nmin:Nmin+min(Nmin,np.shape(A)[0]-Nmin),qwe]=A[Nmin-min(Nmin,np.shape(A)[0]-Nmin):Nmin,qwe][::-1]
        #A[Nmin-min(Nmin,np.shape(A)[0]-Nmin):Nmin,qwe]=A[Nmin:Nmin+min(Nmin,np.shape(A)[0]-Nmin),qwe][::-1]
    for qwe in range(xmin,xmax,1):
        S=A[:,qwe]        
        pcterror1=0.5*np.amax(S)
        for pp in range(0,len(S)-1,1):
            if ((S[pp]-pctmax)<0 and (S[pp+1]-pctmax)>0) or ((S[pp]-pctmax)>0 and (S[pp+1]-pctmax)<0):
                Nlft=pp
                break
        for pp in range(len(S)-2,Nlft+50,-1):
            if ((S[pp]-pctmax)<0 and (S[pp+1]-pctmax)>0) or ((S[pp]-pctmax)>0 and (S[pp+1]-pctmax)<0):
                Nrght=pp
                break
        Nmin2=int((Nlft+Nrght)/2)
        Error2.append(Nmin2)
        
        
    for qwe in range(xmin,xmax,1):
        S=A[:,qwe]
        pctmax=0.3*np.amax(S)
        for pp in range(0,len(S)-1,1):
            if ((S[pp]-pctmax)<0 and (S[pp+1]-pctmax)>0) or ((S[pp]-pctmax)>0 and (S[pp+1]-pctmax)<0):
                Nlft=pp
                break
        for pp in range(len(S)-2,Nlft+50,-1):
            if ((S[pp]-pctmax)<0 and (S[pp+1]-pctmax)>0) or ((S[pp]-pctmax)>0 and (S[pp+1]-pctmax)<0):
                Nrght=pp
                break
        Nmin=int((Nlft+Nrght)/2)
        #A[Nmin:Nmin+min(Nmin,np.shape(A)[0]-Nmin),qwe]=A[Nmin-min(Nmin,np.shape(A)[0]-Nmin):Nmin,qwe][::-1]
        #A[Nmin-min(Nmin,np.shape(A)[0]-Nmin):Nmin,qwe]=A[Nmin:Nmin+min(Nmin,np.shape(A)[0]-Nmin),qwe][::-1]
        Error3.append(Nmin)
        
        
        
    for qwe in range(xmin,xmax,1):
        S=A[:,qwe]
        pctmax=0.2*np.amax(S)
        for pp in range(0,len(S)-1,1):
            if ((S[pp]-pctmax)<0 and (S[pp+1]-pctmax)>0) or ((S[pp]-pctmax)>0 and (S[pp+1]-pctmax)<0):
                Nlft=pp
                break
        for pp in range(len(S)-2,Nlft+50,-1):
            if ((S[pp]-pctmax)<0 and (S[pp+1]-pctmax)>0) or ((S[pp]-pctmax)>0 and (S[pp+1]-pctmax)<0):
                Nrght=pp
                break
        Nmin=int((Nlft+Nrght)/2)
        #A[Nmin:Nmin+min(Nmin,np.shape(A)[0]-Nmin),qwe]=A[Nmin-min(Nmin,np.shape(A)[0]-Nmin):Nmin,qwe][::-1]
        #A[Nmin-min(Nmin,np.shape(A)[0]-Nmin):Nmin,qwe]=A[Nmin:Nmin+min(Nmin,np.shape(A)[0]-Nmin),qwe][::-1]
        Error4.append(Nmin)


    for qwe in range(xmin,xmax,1):
        S=A[:,qwe]
        pctmax=0.6*np.amax(S)
        for pp in range(0,len(S)-1,1):
            if ((S[pp]-pctmax)<0 and (S[pp+1]-pctmax)>0) or ((S[pp]-pctmax)>0 and (S[pp+1]-pctmax)<0):
                Nlft=pp
                break
        for pp in range(len(S)-2,Nlft+50,-1):
            if ((S[pp]-pctmax)<0 and (S[pp+1]-pctmax)>0) or ((S[pp]-pctmax)>0 and (S[pp+1]-pctmax)<0):
                Nrght=pp
                break
        Nmin=int((Nlft+Nrght)/2)
        #A[Nmin:Nmin+min(Nmin,np.shape(A)[0]-Nmin),qwe]=A[Nmin-min(Nmin,np.shape(A)[0]-Nmin):Nmin,qwe][::-1]
        #A[Nmin-min(Nmin,np.shape(A)[0]-Nmin):Nmin,qwe]=A[Nmin:Nmin+min(Nmin,np.shape(A)[0]-Nmin),qwe][::-1]
        Error5.append(Nmin)


        #A[Nmin:Nmin+min(Nmin,np.shape(A)[0]-Nmin),qwe]=A[Nmin-min(Nmin,np.shape(A)[0]-Nmin):Nmin,qwe][::-1]
        #A[Nmin-min(Nmin,np.shape(A)[0]-Nmin):Nmin,qwe]=A[Nmin:Nmin+min(Nmin,np.shape(A)[0]-Nmin),qwe][::-1]

        #A[Nmin:Nmin+min(Nmin,np.shape(A)[0]-Nmin),qwe]=A[Nmin-min(Nmin,np.shape(A)[0]-Nmin):Nmin,qwe][::-1]
        #A[Nmin-min(Nmin,np.shape(A)[0]-Nmin):Nmin,qwe]=A[Nmin:Nmin+min(Nmin,np.shape(A)[0]-Nmin),qwe][::-1]
    for qwe in range(0,xmax,1):
        Error.append(max(abs(Axis[qwe]-Error1[qwe]),abs(Axis[qwe]-Error2[qwe]),abs(Error1[qwe]-Error2[qwe]), abs(Error1[qwe]-Error3[qwe]), abs(Error1[qwe]-Error4[qwe]), abs(Error1[qwe]-Error5[qwe]),abs(Axis[qwe]-Error2[qwe]),
                         abs(Axis[qwe]-Error3[qwe]), abs(Axis[qwe]-Error4[qwe]), abs(Axis[qwe]-Error5[qwe]), abs(Error2[qwe]-Error3[qwe]),abs(Error2[qwe]-Error4[qwe]),abs(Error2[qwe]-Error5[qwe]),abs(Error3[qwe]-Error4[qwe]),abs(Error3[qwe]-Error5[qwe]),abs(Error4[qwe]-Error5[qwe])))
        print(qwe, Nmin)
        
    for qwe in range(0,xmax,1):
        RealAxis.append(int((Axis[qwe]+Error1[qwe]+Error2[qwe]+Error3[qwe]+Error4[qwe]+Error5[qwe])/6))
        print(qwe, Nmin)
             
        
        
    PredefinedAxis=512
    #PredefinedAxis=np.mean(Axis)

    A[PredefinedAxis-min(PredefinedAxis,np.shape(A)[0]-PredefinedAxis):PredefinedAxis]=A[PredefinedAxis:PredefinedAxis+min(PredefinedAxis,np.shape(A)[0]-PredefinedAxis)][::-1]
    #A[PredefinedAxis:PredefinedAxis+min(PredefinedAxis,np.shape(A)[0]-PredefinedAxis)]=A[PredefinedAxis-min(PredefinedAxis,np.shape(A)[0]-PredefinedAxis):PredefinedAxis][::-1]
    '''for qwe in range(xmin,xmax,1):
        A[:,qwe]=np.roll(A[:,qwe],PredefinedAxis-Axis[qwe-xmin])'''

    #A[510:1020]=A[0:510][::-1]
    #A[Nmin-min(Nmin,np.shape(A)[0]-Nmin):Nmin]=A[Nmin:Nmin+min(Nmin,np.shape(A)[0]-Nmin)][::-1]
    #A[Nmin:Nmin+min(Nmin,np.shape(A)[0]-Nmin)]=A[Nmin-min(Nmin,np.shape(A)[0]-Nmin):Nmin][::-1]
    M,N=np.shape(A)
    if wherewastheplasma=='right':
        A=np.fliplr(A)
        
    A[:,:howmuchnotsee]=0
    return(A,RealAxis,Error)

'''

qwe=79
plt.plot(A[:,qwe])
plt.scatter(RealAxis[qwe], np.amax(A[:,qwe]))

plt.errorbar(np.arange(0,512,1),RealAxis,yerr=Error)
plt.plot(np.arange(0,512,1),np.arange(0,512,1)*0+512)

Error1=gaussian_filter1d(Error,sigma=5)
RealAxis1=gaussian_filter1d(RealAxis,sigma=1)
'''

'''
inter=io.imread('K:\\Work\\PALS\\taddius\\cropped_interferograms\\52985\\orig\\aCrop-52985_1.tif')
for i in range(0,70,1):
    k=int(RealAxis1[i])
    inter[k,i]=100
plt.imshow(inter)
plt.imsave('K:\\Work\\PALS\\taddius\\cropped_interferograms\\52985\\1\\52985_1+axis.tif', np.array(inter).reshape(1024,1024))

'''
'''      
        for qwe in range(xmin,xmax,1):
        S=A[:,qwe]
        for pp in range(0,len(S),1):
            if S[pp]==np.amax(S):
                Nmin=pp
                break  
        Axis.append(Nmin)
        
'''     
        
        
'''
    for i in range(np.shape(A)[1]-1,300,-1):
        S=A[:,i]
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
        A[Nmin:Nmin+min(Nmin,np.shape(A)[0]-Nmin),i]=A[Nmin-min(Nmin,np.shape(A)[0]-Nmin):Nmin,i][::-1]
        print(Nmin)
'''
'''
def mean_of_A:
    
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
 '''
            
def Density_Full(pathto, xmin,xmax, notsee, areNANs):

    A,RealAxis,Error=PALS_routine(pathto,'left',0, areNANs,xmin,xmax)
    um.show_new_image(A,1)
    if A[511,100]==A[512,100]:
        for i in range(0,1024,1):
            A[:,i]=scipy.ndimage.interpolation.shift(A[:,i], 0.5, order=3)
    A[513:1024,:]=A[1:512,:][::-1]
    #A=(cv2.blur(A,(9,9)))

    ''' A[:,300:]=A[:,300:]=0
    A[:300,:]=A[900:,:]=0
    A=(cv2.blur(A,(10,10)))
    '''
    #A=A[1:1391,:]
    #A=A[400:400+662,:329]

    width,height=np.shape(A)


    B=np.copy(A)
    D=np.copy(A)
    
    um.save_image(B,pathto+'PhaseMirrAF1.png')
    np.savetxt(pathto+'PhaseMirrAF1.dat', B)

    B=PI.linear_density(B) 

    um.save_image(B,pathto+'LineardensMirrAF1.png')
    np.savetxt(pathto+'LineardensMirrAF1.dat', B)

    N,M=np.shape(D)

    #D[:10,:]=D[1014:,:]=0
#    result0,resultphase,resultrad,resultshape=PI.calculus_abel_right(A,512,'ABSOLUTE',N,M,3,600,0)
    result0,resultphase,resultrad,resultshape=PI.calculus_abel_vlac(A,512,'ABSOLUTE',N,M,2,900,200)

    result0=result0*(result0>0)
    resultphase=resultphase*(resultphase>0)
    resultphase=cv2.blur(resultphase,(9,9))
    result0=cv2.blur(result0,(9,9))
    
    result0[513:1024,:]=result0[1:512,:][::-1]
    resultphase[513:1024,:]=resultphase[1:512,:][::-1]

    um.show_new_image(resultrad,1)
    um.show_new_image(resultshape,1)
    um.show_new_image(D,1)
    um.show_new_image(resultphase,1)    
    um.show_new_image(result0,1)    
   
    resultradcont=np.zeros_like(resultshape)           
    for i in range(0,M-1,1):
        for j in range (0,N-1,1):
            if ((resultshape[j,i]!=1) and (resultshape[j+1,i]==1)) or ((resultshape[j-1,i]==1) and (resultshape[j,i]!=1)):
                resultradcont[j,i]=1
    for i in range(0,N-1,1):
        for j in range (0,M-1,1):
            if ((resultshape[i,j]!=1) and (resultshape[i,j+1]==1)) or ((resultshape[i,j-1]==1) and (resultshape[i,j]!=1)):
                resultradcont[i,j]=1   
    um.show_new_image(resultradcont,1)

    '''
    resultradcont1=np.zeros_like(image)
    resultradcont1[:,:np.shape(resultradcont)[1]]=resultradcont
    plt.imshow(resultradcontsmall)
    plt.imshow(1*image+(200*resultradcont))
    cv2.imwrite(pathto+'Interferogram+contour.jpg',1*image+(200*np.roll(resultradcont,-0,axis=0)))

       
    Dsmall=np.zeros((1024,1024))
    resultshapesmall=np.zeros((1024,1024))
    result0small=np.zeros((1024,1024))
    resultradcontsmall=np.zeros((1024,1024))
    
    AngleSmall=np.zeros((1024,1024))
    AngleSmall[212:812,:883]=angle1[600:1200,:]
    
    AngleLeftSymSmall=np.zeros((1024,1024))
    AngleLeftSymSmall[212:812,:883]=AngleLeftSym[600:1200,:]

    AngleRightSymSmall=np.zeros((1024,1024))
    AngleRightSymSmall[181:843,:329]=AngleRightSym

    SleftSmall=np.zeros((1024,1024))
    SleftSmall[212:812,:883]=Sleft[400:1000,:]

    SrightSmall=np.zeros((1024,1024))
    SrightSmall[181:843,:329]=Sright
    
    resultsmall=np.zeros((1024,1024))
    resultsmall[181:843,:329]=result

    resultphasesmall=np.zeros((1024,1024))
    resultphasesmall[181:843,:329]=resultphase

    fieldsmall=np.zeros((1024,1024))
    fieldsmall[181:843,:329]=field

    Dsmall[136:887,:214]=D
    resultshapesmall[136:887,:214]=resultshape
    result0small[136:887,:214]=result0
    resultradcontsmall[136:887,:214]=resultradcont
    
    um.show_new_image(result0[400:640,0:85],1)
    '''
    um.save_image(resultphase,pathto+'resultphase_geg.png')
    um.save_image(result0,pathto+'result0_geg.png')
    np.savetxt(pathto+'resultphase.dat', resultphase)
    np.savetxt(pathto+'result0.dat', result0)
    #np.savetxt( 'D:\\PALS\\Comprison  ne and phase with Jurii\\resultphase.dat', resultphase)
    '''   
    resultshapeAb=np.zeros_like(result0)
    for i in range(0,M-1,1):
        for j in range (0,N-1,1):
            if ((result0[j,i]<1e17) and (result0[j+1,i]>1e17)) or ((result0[j-1,i]>1e17) and (result0[j,i]<1e17)):
                resultshapeAb[j,i]=1

    for i in range(0,N-1,1):
        for j in range (0,M-1,1):
            if ((result0[i,j]<1e17) and (result0[i,j+1]>1e17)) or ((result0[i,j-1]>1e17) and (result0[i,j]<1e17)):
                resultshapeAb[i,j]=1  
    '''               
                
           
    return(result0,resultphase,D,B,resultshape,resultradcont,RealAxis,Error)
    
def GetPolarImages_old(pathto,name):
    image=Anglefft.load_image(pathto+str(name)+'.png')
    imageref=Anglefft.load_image(pathto+str(name)+'ref.png')  
    imagerefshifted=np.zeros_like(imageref)
    imagerefshifted[:,1:]=imageref[:,:-1]
    print(np.amax(image)/np.amax(imagerefshifted))
    print('you probably want to change brigntness, yes?')
    image=image*(np.mean(imagerefshifted[0:600,100:])/np.mean(image[0:600,100:]))
    return(image,imagerefshifted)
    
def GetPolarImages(pathto,name):
    try:
        image=io.imread(pathto+str(name)+'.tif')
        imageref=io.imread(pathto+str(name)+'ref.tif')
    except:
        pass
    try:
        image=io.imread(pathto+str(name)+'.bmp')
        imageref=io.imread(pathto+str(name)+'ref.bmp')
    except:
        pass

    a,b,*arg=np.shape(image)
    #print(np.mean(imageref[:,int(b-b/5):b])/np.mean(image[:,int(b-b/5):b]))
    #image=image*(np.mean(imageref[:,int(b-b/5):b])/np.mean(image[:,int(b-b/5):b]))
    print(np.mean(imageref[0:100,100:150])/np.mean(image[0:100,100:150]))
    image=image*(np.mean(imageref[0:100,100:150])/np.mean(image[0:100,100:150]))

    return(image,imageref)

    
def CutSomething(Aa,percents,diapasone1,diapasone2):
    Aaa=Aa*(Aa>percents*np.amax(Aa[diapasone1,diapasone2]))
    return(Aaa)

def find_gamma(image,imagerefshifted,a,b):
    image1=Anglefft.filterwindownp(image,a,b,300,0)
    imageref1=Anglefft.filterwindownp(imagerefshifted,a,b,300,0)
    gamma1=np.zeros_like(image)
    men=0
    for i in range(0,np.shape(image)[0],1):
        for j in range(0,np.shape(image)[1],1):
            try:
                gamma1[i,j]=sqrt(2*(image1[i,j]/imageref1[i,j])-1)
            except:
                if (2*(image1[i,j]/imageref1[i,j])-1)<0:
                    men+=1
                    gamma1[i,j]=1
                    pass
    return(gamma1)
    
def optimise(image,imagerefshifted,gamma):
    #pyfftw.interfaces.cache.enable()
    #pyfftw.config.NUM_THREADS = multiprocessing.cpu_count()
    deviationarray=np.ones((1000,1000))
    for a in range(15,20,1):
        for b in range(10,15,1):
            print(a,b,flush=True)
            gamma1=find_gamma(image,imagerefshifted,a,b)
            #SD=np.corrcoef(gamma1[500:1548,0:750].flat,gamma[500:1548,0:750].flat)[1,0]
            SD=mean_squared_error(gamma1[500:1548,0:750],gamma[500:1548,0:750])
            deviationarray[a,b]=SD
    return(deviationarray)
'''    
deviationarray2=optimise(image,imagerefshifted,gamma)
plt.plot(deviationarray2[:,40],marker='o')
plt.ylim(bottom=0.9)
plt.plot(deviationarray1[:,80])
plt.ylim(bottom=0.9)

plt.plot(deviationarray2[:,210],marker='o')
'''
def makeshape(imageshape):
    width,height=np.shape(resultshape)
    x=np.zeros((10000,2))
    k=0
    for i in range(0,width,1):
        for j in range (0,height,1):
            if resultshape[i,j]==1:
                x[k,0]=i
                x[k,1]=j
                k=k+1
    
    draw=ImageDraw.Draw.arc()
    
def fittosquare(A,x):
    fitted=np.zeros((x,x))
    width,height=np.shape(A)
    delta=(x-width)//2
    fitted[delta:delta+width,0:height]=A  
    return(fitted)
#gamma1=find_gamma(image,imagerefshifted,81,21)   
def start():


    pathto='K:\\Work\\PALS\\52992\\52992-raw_cropped_interferograms\\1\\'
    #pathto='K:\\52992_1_Angle\\'
    name='Crop-52992_1'

    #pathto='K:\\Work\\PALS\\52992\\52992-raw_cropped_interferograms\\'
    result01,resultphase,D,B,resultshape,resultradcont,RealAxis,Error=Density_Full(pathto,0,512,0,False)
    um.show_new_image(result01,1)

    #gamma1=rotateImage(gamma1, 2)
        
    resultshape=result01>1e18
    
    
    um.show_new_image(resultshape,1)
    
    image,imageref=GetPolarImages(pathto,name)
    um.show_new_image(imageref,1)

    gamma1=find_gamma(image,imageref,100,50)
    
    #gamma1=find_gamma(back_shot,back_ref_dif,50,40)

    um.show_new_image(gamma1,1)
    #plt.plot(gamma1[:,100])

    initialangle=-1.53589

    angle=(-np.arccos(gamma1*np.cos(initialangle))-initialangle)
    #angle=angle-np.mean(angle[500:1250,750:1000])
    plt.plot(angle[:,100]*180/pi)     
    '''
    initialangle=0.0349066
    angle=(np.arcsin(gamma1*sin(initialangle))-initialangle)
    #angle=np.fliplr(angle)
    um.show_new_image((angle)[186:1400,927:1663],1)
    '''
    angle1=angle
    um.show_new_image(angle1[:,:],1)
    N,M=np.shape(angle1)
    
    #S1,Sleft,Sleft1,Sright,Sright1, MinListap,MaxListap,AngleAxis=findSeasy(angle1,512,0)
    #AngleAxis=AngleAxis[::-1]
    
    #axis=512
    axis=512
    '''
    S1tmp=np.zeros_like(S1)
    Slefttmp=np.zeros_like(Sleft)
    Sleft1tmp=np.zeros_like(Sleft1)
    Srighttmp=np.zeros_like(Sright)
    Sright1tmp=np.zeros_like(Sright1)
    coefficient=norm.pdf(np.linspace(-512,512,1024),loc=6, scale=16)
    #plt.plot(coefficient[:],'r')        
    
    for i in range(-100,101,1):
        S1,Sleft,Sleft1,Sright,Sright1=findSknownaxis(np.roll(angle1,0,axis=0),150,0,512)
        S1tmp=S1tmp+S1*coefficient[518+i]
        Slefttmp=Slefttmp+Sleft*coefficient[518+i]
        Sleft1tmp=Sleft1tmp+Sleft1*coefficient[518+i]
        Srighttmp=Srighttmp+Sright*coefficient[518+i]
        Sright1tmp=Sright1tmp+Sright1*coefficient[518+i]
        plt.plot(Sleft1[400:600,100]*coefficient[518+i])  
    '''  

    #S1,Sleft,Sleft1,Sright,Sright1=findSknownaxis(np.roll(angle1,0,axis=0),512,0,axis) 
    S1,Sleft,Sleft1,Sright,Sright1,Snorm=findSknownaxis1(np.roll(angle1,Shift,axis=0),512,-1,axis,resultradcont, Phase=result01, shift='Gauss_Shift')        #Gauss_Shift, No_Shift, Uniform_Shift or Phase_Shift, line_through_zero
    #S1,AngleLeftSym,Sleft,AngleRightSym,Sright,AngleAxis=findSeasyUpDown(angle1,500,0,axis,resultradcont)
    #S1,AngleLeftSym,Sleft,AngleRightSym,Sright,MinListap,MaxListap,AngleAxis=findSeasy(angle1,120,0)
    '''for i in range(0,1024,1):
        Sleft1[:,i]=scipy.ndimage.interpolation.shift(Sleft1[:,i], -0.5, order=3)
        '''
    #Sleft=cv2.blur(Sleft,(10,10))
    #Sleft=Sleft*(Sleft>0)    
    um.show_new_image(Sleft,1)
    um.show_new_image(Sleft1,1)
    plt.plot(D[:,120]) 
    plt.plot(Sleft1_aga[:,120])
    plt.plot(Sleft11[:,41])
    
    plt.plot(Sleft[:,70])
    plt.plot(angle1[:,70])

    #Shift=5
    S1,Sleft,Sleft1,Sright,Sright1,Snorm=findSknownaxis1(np.roll(angle1,Shift,axis=0),512,-1,axis,resultradcont, Phase=result01, shift='line_through_zero_tweak')        #No_Shift, Uniform_Shift or Phase_Shift, line_through_zero
    #Sleft[513:,:]=-Sleft[1:512,:][::-1]
    
    for i in range(0,1024,1):
        Sleft[:,i]=scipy.ndimage.interpolation.shift(Sleft[:,i], -0.5, order=3)

    Sleft1[int(N/2)-15:int(N/2)+1+15,:]=cv2.blur(Sleft1[int(N/2)-15:int(N/2)+1+15,:],(9,9))
    Sleft1[:,:]=cv2.blur(Sleft1[:,:],(3,3))
    
    Sleft_me[512-15:513+15,:]=cv2.blur(Sleft_me[512-15:513+15,:],(9,9))
    Sleft_me[:,:]=cv2.blur(Sleft_me[:,:],(3,3))

    
    '''    
    Sright=cv2.blur(Sright,(10,10))
    Sright=Sright*(Sright>0)    
    um.show_new_image(AngleRightSym,1)
    um.show_new_image(Sright,1)
    
    #Sright=np.fliplr(Sright)
    
    S1=cv2.blur(S1,(10,10))
    S1=S1*(S1>0)   
    um.show_new_image(S1,1)

    #S1=np.fliplr(S1)
    '''
    N,M=np.shape(S1)
    result000,result000_like_dens=PI.calculus_abel_magnetic(cv2.blur(Sleft1,(3,3)),N,M,2,512,0,resultradcont,ignoreborder=False)
    result000=cv2.blur(result000,(5,5))
    
    #result=result*(np.mean(result000[550:600,70]))/(np.mean(result[550:600,70]))
    
    plt.plot(cv2.blur(Sleft1,(1,1))[:,150])
    plt.plot(result000[:,100])
    plt.plot(result01[:,100],'r')

    #result=result*(result>0)
    result000=cv2.blur(result000,(9,9))


    #um.show_new_image(result[300:800,0:300],1)
    #CutSomething(result,0.01,(824,1224),(xfinish,xstart)
    #CutSomething(resultphase1,0.01,(824,1224),(xfinish,xstart))
def calculate_field(result000, result01,resultradcont, ignoreborder=False):
    N,M=np.shape(result01)
    result1=result000#_like_dens   #cut2 #result000#*(result>0.01)
    resultphase1=result01#*(ASim>1e18) #resultphase1=ASim*np.amax(resultphase)/np.amax(ASim)
    #um.show_new_image(result1,1)
    #um.show_new_image(resultphase1,1)
    field=np.zeros_like(resultphase1)
    kkkk=0
    try:
        del(Nmin1,Nmin2)
    except:
        pass
    for j in range (M,0,-1):
        try:
            for jj in range(N-1,int(N/2),-1):
                if resultradcont[jj,j]==True:
                    Nmin1=jj
                    break
            for jj in range(0,int(N/2),1):
                if resultradcont[jj,j]==True:
                    Nmin2=jj
                    break        
            if ignoreborder==True:
                Nmin1=1022
                Nmin2=1
            for i in range (Nmin2,Nmin1,1):
                if (resultphase1[i,j]>=1e-10):
                    field[i,j]=(((1.7*10**3)*(result1[i,j]/resultphase1[i,j])/(808e-7)))*(abs(int(N/2)-i)/(int(Nmin1-Nmin2)/2))*1e-6 #*(abs((N/2)-i))*3.6e-4*1e-6#WRONG?!
                    #print((abs((N/2)-i)/(int(Nmin1-Nmin2)/2)))
            kkkk=kkkk+1
            print(j)
        except:
            print('smth wrong')
            pass
                
        
    field[:,kkkk:]=0          
    #um.show_new_image(field,1)
    #field=field*(field<10)
    #field=field*(field>-10)
    #field[512:,:]=cv2.blur(field[512:,:],(5,5))
    #field[0:int(N/2)+1,:]=field[int(N/2):,:][::-1]
    field[0:int(N/2),:]=field[int(N/2):,:][::-1]

    field[int(N/2),:]=0

    #um.show_new_image(field[:,15:],1)
    
    #field[512:1024]=-field[512:1024]
    #plt.imshow(field11[:,10:410], vmin=-2, vmax=2, cmap=My_Colormaps.my_inv)
    #cbar=plt.colorbar()
    #plt.close()

    return(field)

def calculate_field_virt(result000, result01,resultradcont, ignoreborder=False):
    N,M=np.shape(result01)
    result1=result000#_like_dens   #cut2 #result000#*(result>0.01)
    resultphase1=result01#*(ASim>1e18) #resultphase1=ASim*np.amax(resultphase)/np.amax(ASim)
    #um.show_new_image(result1,1)
    #um.show_new_image(resultphase1,1)
    field=np.zeros_like(resultphase1)
    kkkk=0
    try:
        del(Nmin1,Nmin2)
    except:
        pass
    for j in range (M,0,-1):
        try:
            for jj in range(N-1,int(N/2),-1):
                if resultradcont[jj,j]==True:
                    Nmin1=jj
                    break
            for jj in range(0,int(N/2),1):
                if resultradcont[jj,j]==True:
                    Nmin2=jj
                    break        
            if ignoreborder==True:
                Nmin1=1023
                Nmin2=1
            for i in range (Nmin2,Nmin1,1):
                if (resultphase1[i,j]>=1e-10):
                    field[i,j]=(((1.7*10**3)*(result1[i,j]/resultphase1[i,j])/(808e-7)))*(abs((511.5)-i)/(int(Nmin1-Nmin2)/2))*1e-6 #*(abs((N/2)-i))*3.6e-4*1e-6#WRONG?!
                    #print((abs((N/2)-i)/(int(Nmin1-Nmin2)/2)))
            kkkk=kkkk+1
            print(j)
        except:
            print('smth wrong')
            pass
                
        
    field[:,kkkk:]=0          
    #um.show_new_image(field,1)
    #field=field*(field<10)
    #field=field*(field>-10)
    #field[512:,:]=cv2.blur(field[512:,:],(5,5))
    field[0:512,:]=field[512:,:][::-1]
    #field[512,:]=0

    #um.show_new_image(field[:,15:],1)
    
    #field[512:1024]=-field[512:1024]
    #plt.imshow(field11[:,10:410], vmin=-2, vmax=2, cmap=My_Colormaps.my_inv)
    #cbar=plt.colorbar()
    #plt.close()

    return(field)
        
'''
plt.imshow(ASim[:,:],cmap=My_Colormaps.my_inv)
cbar=plt.colorbar()
'''

def compareData():
    
    FieldMaxDifference=abs(1-np.amax(np.roll(field,-Shift,axis=0)[:,:])/(np.amax(fieldSim[:,:])/1e6))*100      
    FieldMaxDifference15=abs(1-np.amax(np.roll(field,-Shift,axis=0)[:,15:])/(np.amax(fieldSim[:,15:])/1e6))*100
    FieldMaxDifference15x200=abs(1-np.amax(np.roll(field,-Shift,axis=0)[:,15:200])/(np.amax(fieldSim[:,15:200])/1e6))*100

    FieldMaxDifferenceAxis=abs(1-np.amax(np.roll(field,-Shift,axis=0)[412:612,15:])/(np.amax(fieldSim[412:612,15:])/1e6))*100  

    
    AngleMaxDifference=abs(1-np.amax(np.roll(angle1,-Shift,axis=0)[:,15:])/(np.amax(phiSim[:,15:])))*100
    AngleMaxDifference15=abs(1-np.amax(np.roll(angle1,-Shift,axis=0)[:,15:])/(np.amax(phiSim[:,15:])))*100

    PhaseMaxDifference=abs(1-np.amax(np.roll(result0,-Shift,axis=0)[:,:])/(np.amax(ASim[:,:])))*100
    PhaseMaxDifference15=abs(1-np.amax(np.roll(result0,-Shift,axis=0)[:,15:])/(np.amax(ASim[:,15:])))*100
    
    Fxmse,Fxssim,Fcorrflat,Fcoins,Fcorrmy=um.comparatorForField(np.roll(field,-Shift,axis=0),fieldSim/1e6)
    Fxmse15,Fxssim15,Fcorrflat15,Fcoins15,Fcorrmy15=um.comparatorForField(np.roll(field,-Shift,axis=0)[:,15:],fieldSim[:,15:]/1e6) 

    FxmseAxis,FxssimAxis,FcorrflatAxis,FcoinsAxis,FcorrmyAxis=um.comparatorForField(np.roll(field,-Shift,axis=0)[500:524,15:200],fieldSim[500:524,15:200]/1e6) 

    
    Axmse,Axssim,Acorrflat,Acoins,Acorrmy=um.comparatorForField(np.roll(angle1,-Shift,axis=0).astype(float),phiSim.astype(float))
    
    Pxmse,Pxssim,Pcorrflat,Pcoins,Pcorrmy=um.comparatorForField(np.roll(result0,-Shift,axis=0),ASim)
    Pxmse15,Pxssim15,Pcorrflat15,Pcoins15,Pcorrmy15=um.comparatorForField(np.roll(result0,-Shift,axis=0)[:,15:],ASim[:,15:])
    
    plt.plot(np.roll(field,-0,axis=0)[512-100:512+100,100])
    plt.plot(fieldSim[512-100:512+100,100]/1e6,'r')
    plt.savefig(pathto+'fields at 100_close.png',dpi=300,bbox_inches='tight')
    plt.close()
    
    plt.plot(np.roll(field,-0,axis=0)[:,100])
    plt.plot(fieldSim[:,100]/1e6,'r')
    plt.savefig(pathto+'fields at 100.png',dpi=300,bbox_inches='tight')
    plt.close()
    
    plt.plot(np.roll(angle1,-0,axis=0)[:,150])
    plt.plot(phiSim[:,150],'r')
    plt.savefig(pathto+'angle at 100.png',dpi=300,bbox_inches='tight')
    plt.close()
    
    plt.plot(np.roll(result01,-0,axis=0)[:,100])
    plt.plot(ASim[:,100],'r')
    plt.savefig(pathto+'density at 100.png',dpi=300,bbox_inches='tight')
    plt.close()    
    
    plt.plot(np.roll(gamma1,-Shift,axis=0)[:,100])
    plt.plot(gammacompare[:,100])
    plt.savefig(pathto+'gamma at 100.png',dpi=300,bbox_inches='tight')
    plt.close()
    
    plt.plot(np.roll(angle1,-0,axis=0)[500:524,100])
    plt.plot(phiSim[500:524,100],'r')
    
    
    plt.plot(Sleft[:,70])
    plt.savefig(pathto+'Sleft at 100.png',dpi=300,bbox_inches='tight')
    plt.close()
    
    plt.plot(Sleft1[:,70])
    plt.savefig(pathto+'Sleft1 at 100.png',dpi=300,bbox_inches='tight')
    plt.close()
    
    plt.plot(result[:,100])
    plt.savefig(pathto+'S abel at 100.png',dpi=300,bbox_inches='tight')
    plt.close()  
    
    plt.plot(AngleAxis)
    plt.savefig(pathto+'angle axis.png',dpi=300,bbox_inches='tight')
    plt.close()  
  
    um.save_image(result0,pathto+'density.png')
    
    um.save_image(gamma1,pathto+'Gamma.png')
    um.save_image(angle1,pathto+'Angle.png')
    um.save_image(Sleft,pathto+'Angle sym.png')
    um.save_image(Sleft1,pathto+'Angle na y.png')
    um.save_image(result,pathto+'Angle abel.png')
    um.save_image(field,pathto+'Field.png')
    um.save_image(field[:,15:],pathto+'Field 15+.png')
   
    um.save_image(fieldSim,pathto+'fieldSim.png')
    um.save_image(ASim,pathto+'densitySim.png')
    
    
    #comparator.comparatorForField()
    
    
    
def totalCurrent(field11,resultradcont, pixel_size):
    resultrad=resultradcont
    field1=field11*100
    circ=np.zeros_like(field1)
    circderiv=np.zeros_like(field1)
    N,M=np.shape(field1)
    totcurinver=np.zeros((1024,))
    totcurdirect=np.zeros((1024,))
    
    for i in range (0,int(N/2),1):
        for jj in range(N-1,int(N/2),-1):
            if resultrad[jj,i]==True:
                #Nmin1=jj
                Nmin1=1023
                break
        for jj in range(0,int(N/2),1):
            if resultrad[jj,i]==True:
                #Nmin2=jj
                Nmin2=1
                break
        #print('i=',i)
        for k in range(0,int((Nmin1-Nmin2)/2),1):
            #print('k=',k)
            circ[k,i]=(2*pi*k*pixel_size*field1[512+k,i])/(1.25*10**(-6))
        r=np.arange(0,int((Nmin1-Nmin2)/2),1)
        circderiv[0:int((Nmin1-Nmin2)/2)-1,i] = np.diff(circ[0:int((Nmin1-Nmin2)/2),i])/np.diff(r)
    
    for i in range (0,int(N/2),1):
        for jj in range(N-1,int(N/2),-1):
            if resultrad[jj,i]==True:
                #Nmin1=jj
                Nmin1=1023
                break
        for jj in range(0,int(N/2),1):
            if resultrad[jj,i]==True:
                #Nmin2=jj
                Nmin2=1
                break
            
        state=5
        temp1=0
        Nlevgran=0
        Npravgran=0
        begin=1
        for k in range(0,int((Nmin1-Nmin2)/2),1):
            if circderiv[k,i]<=0 and begin==1:
                Nlevgran=k
                begin=0
                state=1
            if ((circderiv[k,i]>=0 and circderiv[k+1,i]<0) or (circderiv[k,i]>0 and circderiv[k+1,i]<=0))  and state==5:
                Nlevgran=k
                state=1
            if ((circderiv[k,i]<0 and circderiv[k+1,i]>=0) or (circderiv[k,i]<=0 and circderiv[k+1,i]>0)) and state==1:
                Npravgran=k+1
                state=0
            if state==0:
                temp1=temp1+abs(circ[Nlevgran,i]-circ[Npravgran,i])
                state=5
                #print("-",Nlevgran,Npravgran, circ[Nlevgran,i]-circ[Npravgran,i])

            
        state=5
        temp2=0
        begin=1
        Nlevgran=0
        Npravgran=0

        for k in range(0,int((Nmin1-Nmin2)/2)+1,1):
            if circderiv[k,i]<=0 and begin==1:
                temp2=temp2+circ[k-1,i]  
                begin=0
                print(circ[k-1,i],k,'begin')
            if ((circderiv[k,i]<=0 and circderiv[k+1,i]>0) or (circderiv[k,i]<0 and circderiv[k+1,i]>=0)) and state==5:
                Nlevgran=k+1
                state=1
            if ((circderiv[k,i]>0 and circderiv[k+1,i]<=0) or (circderiv[k,i]>0 and circderiv[k+1,i]<=0)) and state==1:
                Npravgran=k
                state=0
                
            if state==0 and Npravgran==int((Nmin1-Nmin2)/2)-2:
                Npravgran=int((Nmin1-Nmin2)/2)
                temp2=temp2+abs(circ[Nlevgran,i]-circ[Npravgran,i])
                state=5
                #print('+',Nlevgran,Npravgran, circ[Nlevgran,i]-circ[Npravgran,i])  

            if state==0 and Npravgran!=int((Nmin1-Nmin2)/2)-2:
                temp2=temp2+abs(circ[Nlevgran,i]-circ[Npravgran,i])
                state=5
                #print('+',Nlevgran,Npravgran, circ[Nlevgran,i]-circ[Npravgran,i])  
                
       
        totcurinver[i]=temp1
        totcurdirect[i]=temp2
                     
    plt.plot(totcurdirect) 
    plt.plot(totcurinver) 
      
    um.show_new_image(circ,1)
    
    return(totcurdirect, totcurinver, circ)

def curDens(field11,resultrad, pixel_size_r, pixel_size_z):
    field1=field11*100
    circrad=np.zeros_like(field1)
    circz=np.zeros_like(field1)
    N,M=np.shape(field1)
    fieldpor=np.zeros_like(field1)
    fieldpoz=np.zeros_like(field1)
    fielddelr=np.zeros_like(field1)
    
    MinZ=0 
    Nmin2=1
    Nmin1=1023
    MaxZ=1023
    for i in range(0,int(N),1):
        for jj in range(N-1,int(N/2),-1):
            if resultrad[jj,i]==True:
                #Nmin1=jj
                Nmin1=1022
                break
        for jj in range(0,int(N/2),1):
            if resultrad[jj,i]==True:
                #Nmin2=jj
                Nmin2=1
                break
        r=np.arange(0,int(abs(Nmin2-Nmin1)/2),1)*pixel_size_r  
        fieldpor[int(N/2):int(N/2)+int(abs(Nmin2-Nmin1)/2)-1,i] = np.diff(field1[int(N/2):int(N/2)+int(abs(Nmin2-Nmin1)/2),i])/np.diff(r)

    for i in range(0,int(N),1):
        for jj in range(N-1,int(N/2),-1):
            if resultrad[jj,i]==True:
                #Nmin1=jj
                Nmin1=1022
                break
        for jj in range(0,int(N/2),1):
            if resultrad[jj,i]==True:
                Nmin2=1
                break
        r=np.arange(0,int(abs(Nmin2-Nmin1)/2),1)*pixel_size_r
        fielddelr[int(N/2):int(N/2)+int(abs(Nmin2-Nmin1)/2),i] = (field1[int(N/2):int(N/2)+int(abs(Nmin2-Nmin1)/2),i])/(r)
    fielddelr[int(N/2),:] = fielddelr[int(N/2)+1,:]
        
    maxrad=0
    for i in range(0,int(N),1):
        for jj in range(N-1,int(N/2),-1):
            if resultrad[jj,i]==True:
                #Nmin1=jj
                Nmin1=1022
                break
        for jj in range(0,int(N/2),1):
            if resultrad[jj,i]==True:
                #Nmin2=jj
                Nmin2=1
                break
        if int(abs(Nmin2-Nmin1)/2)>maxrad:
            maxrad=int(abs(Nmin2-Nmin1)/2)  
    
    
    for i in range(int(N/2),int(N/2)+maxrad,1):
        for jj in range(1,int(N/2),1):
            if resultrad[i,jj]==True:
                #MinZ=jj
                MinZ=0
                break
        for jj in range(500,MinZ,-1):
            if resultrad[i,jj]==True:
                #MaxZ=jj
                MaxZ=1022
                break    
        z=np.arange(0,int(abs(MaxZ-MinZ)),1)*pixel_size_z
        fieldpoz[i,:int(abs(MaxZ-MinZ))-1] = np.diff(field1[i,:int(abs(MaxZ-MinZ))])/np.diff(z)
    

    for i in range(0,int(N),1):
        for k in range(int(N/2),int(N/2)+maxrad,1):
            circz[k,i]=(fieldpor[k,i]+fielddelr[k,i])/(1.25*10**(-6))
    
    circz[:int(N/2)+1,:]=circz[int(N/2):,:][::-1]
    for i in range(0,int(N),1):
        for k in range(int(N/2),int(N/2)+maxrad,1):
            circrad[k,i]=-(fieldpoz[k,i])/(1.25*10**(-6))
    circrad[:int(N/2)+1,:]=circrad[int(N/2):,:][::-1]
        
    fullcurr=np.sqrt(circz**2+circrad**2)*np.sign(circz)

    
    return(circz,circrad,fullcurr)

def curDens_virt(field11,resultrad, pixel_size_r, pixel_size_z):
    field1=field11*100
    circrad=np.zeros_like(field1)
    circz=np.zeros_like(field1)
    N,M=np.shape(field1)
    fieldpor=np.zeros_like(field1)
    fieldpoz=np.zeros_like(field1)
    fielddelr=np.zeros_like(field1)
    
    MinZ=0 
    Nmin2=1
    Nmin1=1023
    MaxZ=1023
    for i in range(0,int(N),1):
        for jj in range(N-1,int(N/2),-1):
            if resultrad[jj,i]==True:
                #Nmin1=jj
                Nmin1=1023
                break
        for jj in range(0,int(N/2),1):
            if resultrad[jj,i]==True:
                #Nmin2=jj
                Nmin2=1
                break
        r=np.arange(0,int(abs(Nmin2-Nmin1)/2),1)*pixel_size_r + pixel_size_r/2
        fieldpor[512:512+int(abs(Nmin2-Nmin1)/2)-1,i] = np.diff(field1[512:512+int(abs(Nmin2-Nmin1)/2),i])/np.diff(r)

    for i in range(0,int(N),1):
        for jj in range(N-1,int(N/2),-1):
            if resultrad[jj,i]==True:
                #Nmin1=jj
                Nmin1=1023
                break
        for jj in range(0,int(N/2),1):
            if resultrad[jj,i]==True:
                Nmin2=1
                break
        r=np.arange(0,int(abs(Nmin2-Nmin1)/2),1)*pixel_size_r + pixel_size_r/2
        fielddelr[512:512+int(abs(Nmin2-Nmin1)/2),i] = (field1[512:512+int(abs(Nmin2-Nmin1)/2),i])/(r)
    #fielddelr[512,:] = fielddelr[513,:]
        
    maxrad=0
    for i in range(0,int(N),1):
        for jj in range(N-1,int(N/2),-1):
            if resultrad[jj,i]==True:
                #Nmin1=jj
                Nmin1=1023
                break
        for jj in range(0,int(N/2),1):
            if resultrad[jj,i]==True:
                #Nmin2=jj
                Nmin2=1
                break
        if int(abs(Nmin2-Nmin1)/2)>maxrad:
            maxrad=int(abs(Nmin2-Nmin1)/2)  
    
    
    for i in range(512,512+maxrad,1):
        for jj in range(1,int(N/2),1):
            if resultrad[i,jj]==True:
                #MinZ=jj
                MinZ=0
                break
        for jj in range(500,MinZ,-1):
            if resultrad[i,jj]==True:
                #MaxZ=jj
                MaxZ=1023
                break    
        z=np.arange(0,int(abs(MaxZ-MinZ)),1)*pixel_size_z
        fieldpoz[i,:int(abs(MaxZ-MinZ))-1] = np.diff(field1[i,:int(abs(MaxZ-MinZ))])/np.diff(z)
    

    for i in range(0,int(N),1):
        for k in range(512,512+maxrad,1):
            circz[k,i]=(fieldpor[k,i]+fielddelr[k,i])/(1.25*10**(-6))
    
    circz[:512,:]=circz[512:,:][::-1]
    
    for i in range(0,int(N),1):
        for k in range(512,512+maxrad,1):
            circrad[k,i]=-(fieldpoz[k,i])/(1.25*10**(-6))
    circrad[:512,:]=circrad[512:,:][::-1]
        
    fullcurr=np.sqrt(circz**2+circrad**2)*np.sign(circz)
    
    return(circz,circrad,fullcurr)
    
def integrate_current(current_temp, pixel_size, diameter=False):  
    N,M=np.shape(current_temp)
    totcurdir=np.zeros((N,))
    totcurinv=np.zeros((N,))
    print('diameter=',diameter)
    if diameter==False:
        Nmin1=1022
        Nmin2=1
        print('borders of interferogram')
    else:
        Nmin1=int(N/2)+int((diameter/2)/pixel_size)
        Nmin2=int(N/2)-int((diameter/2)/pixel_size)
        print('from',Nmin2, 'to', Nmin1)

    for i in range(0,int(N),1):
        temp1=0
        for k in range(int(N/2),Nmin1,1):
            temp1=temp1+2*pi*current_temp[k,i]*(current_temp[k,i]>0)*(k-int(N/2)+0.5)*pixel_size*pixel_size
        totcurdir[i]=temp1
        
        temp2=0
        for k in range(int(N/2),Nmin1,1):
            temp2=temp2+2*pi*current_temp[k,i]*(current_temp[k,i]<0)*(k-int(N/2)+0.5)*pixel_size*pixel_size
        totcurinv[i]=temp2
    return(totcurdir,totcurinv)
            
def integrate_current_R(current_temp, pixel_size_r, pixel_size_z, diameter=False):  
    N,M=np.shape(current_temp)
    totcurdir=np.zeros((int(M/2),))
    totcurinv=np.zeros((int(M/2),))
    print('diameter=',diameter)
    if diameter==False:
        Nmin1=1022
        Nmin2=1
        print('borders of interferogram')
    else:
        Nmin1=int(N/2)+int((diameter/2)/pixel_size_r)
        Nmin2=int(N/2)-int((diameter/2)/pixel_size_r)
        print('from',Nmin2, 'to', Nmin1)

    for rr in range(int(N/2),Nmin1,1):
        temp1=0
        for zz in range(0,int(N),1):
            temp1=temp1+2*pi*current_temp[rr,zz]*(current_temp[rr,zz]>0)*(rr-int(N/2))*pixel_size_r*pixel_size_z
        totcurdir[rr-int(N/2)]=temp1
        
        temp2=0
        for zz in range(0,int(N),1):
            temp2=temp2+2*pi*current_temp[rr,zz]*(current_temp[rr,zz]<0)*(rr-int(N/2))*pixel_size_r*pixel_size_z
        totcurinv[rr-int(N/2)]=temp2
    return(totcurdir,totcurinv)

'''
plt.plot(S1[:,qwe]) #512-100:512+100
plt.plot(S[:,qwe],linestyle ='--') #512-100:512+100

plt.plot((((D[:,qwe]/np.amax(D[:,qwe])))**2)*0.002094388,color ='b',linestyle ='-') #c8c8c8

#plt.plot(D[:,qwe]**2,color ='b',linestyle ='-')

plt.plot(np.arange(1024),np.arange(1024)*0) #200
plt.plot([512,512],[-0.03,0.03], 'g') #100,100, -0.03,0.03
axes = plt.gca()
axes.set_ylim([-0.03,0.03]) #-0.03,0.03
plt.grid()

S1[:,qwe]=S[:,qwe]-(S[Nmiddle,qwe])*(D[:,qwe]/np.amax(D[:,qwe]))**2

fullcurr=np.sqrt(circz**2+circrad**2)
plt.imshow(abs(cv2.blur(fullcurr,(10,10)))*((cv2.blur(circz,(10,10)))<0),cmap=My_Colormaps.my_inv, vmax=1e12)
cbar=plt.colorbar()

name='53116_3'

lndely=np.zeros_like(ln)
for i in range(256,len(ln),1):
    lndely[i]=ln[i]/((i-256)/224)
lndely[0:256]=lndely[256:len(ln)][::-1]
lndely[256]=(lndely[254]+lndely[257])/2
lndely[255]=(lndely[254]+lndely[257])/2


resultrad (abs(coord1-resultrad[j]))
resultphase=cv2.blur(resultphase,(10,10))
np.rot90
extent=[840,0,-1200,1200]
S1=(Sleft+Sright)/2
um.save_image((field[int(N/2)-200:int(N/2)+200,500:570]),pathto+'PhaseNIR.png')
plt.imshow(np.rot90((cv2.blur(A[200:919,400:760],(20,20))), axes=(1,0)),vmax=5,cmap=My_Colormaps.my_inv,extent=[-2157,2157,0,2160])

plt.imshow((cv2.blur(resultphase[350:774,0:200],(20,20))),cmap=My_Colormaps.my_inv,extent=[0,200*onepix,-212*onepix,212*onepix])
plt.locator_params(axis='x', nbins=2)
plt.xlabel('y, мкм',fontsize='medium')
plt.ylabel('r, мкм',fontsize='medium')
cbar=plt.colorbar(shrink=0.7, aspect=20)


plt.imshow(angle)
np.shape(angle)
plt.imshow((angle),cmap=My_Colormaps.my_inv, extent=[368*onepix,0,-(1016/2)*onepix,(1016/2)*onepix])
plt.locator_params(axis='x', nbins=4)
plt.xlabel('x, мкм',fontsize='medium')
plt.ylabel('r, мкм',fontsize='medium')
cbar=plt.colorbar()
plt.savefig(pathto+'Density',dpi=300,bbox_inches='tight')

plt.imshow(angle[50:674,0:300],cmap=My_Colormaps.my_inv, extent=[0,300*onepix,-312*onepix,312*onepix])
plt.locator_params(axis='x', nbins=3)
plt.xlabel('x, мкм',fontsize='medium')
plt.ylabel('r, мкм',fontsize='medium')
cbar=plt.colorbar(shrink=0.7, aspect=20)
plt.savefig(pathto+'Phase',dpi=300,bbox_inches='tight')


    result=PI.calculus_abel_magnetic(cv2.blur(Sleft,(10,10)),N,M,3,xstart,xfinish)
    result=result*(result>0)


plt.imshow(result[824:1224,xfinish:1735],cmap=My_Colormaps.my_inv)
cbar=plt.colorbar()

result3=result1*(result1>0.05*np.amax(result1[824:1224,xfinish:1735]))
resultphase1=resultphase*(resultphase>0.05*np.amax(resultphase[824:1224,xfinish:xstart]))

um.show_new_image(cv2.blur(image[0:2000,xfinish:2000],(1,1)),1)
um.show_new_image(cv2.blur(result0[0:2000,xfinish:xstart],(10,10)),1)
um.show_new_image(cv2.blur(S[0:2000,xfinish:xstart],(10,10)),1)
um.show_new_image(imageref1[750:1500,xfinish:xstart],1)

um.show_new_image(result0,1)
um.show_new_image(S,1)
plt.plot(cv2.blur((cv2.blur(S[:,qwe],(1,1))),(1,1)))
plt.plot(cv2.blur((cv2.blur(S[:,1700],(100,100))),(100,100)))
plt.plot(gamma[:,100])
plt.plot(gamma1[:,100],marker='o')

plt.plot(S_spl)

image1=Anglefft.filterwindownp(image,10,30,1024,1)

plt.imshow(cv2.blur((gamma1),(1,1)),cmap=My_Colormaps.my_inv)
cbar=plt.colorbar()
gamma[i,j]= 1-0.5*(exp(-updownsize*(i-a/2-100)**2-leftrightsize*(j)**2)-exp(-updownsize*(i-a/2+100)**2-leftrightsize*(j)**2))

extent=[0,721,-1868,1868]
plt.locator_params(axis='x', nbins=2)

plt.imshow(field[:,10:],cmap=My_Colormaps.my_inv, vmin=-1, vmax=1)
plt.xlabel('z, px')
plt.ylabel('y, px')
cbar=plt.colorbar()
plt.savefig('K:\\incline1.jpg',dpi=1000,bbox_inches='tight')

np.savetxt(pathto+'Phase.dat', cut)

cv2.imwrite(pathto+'1_phase_square.jpg',image+np.fliplr(np.amax(image)*resultradcont))


      angle=(np.arccos(gamma1*cos(initialangle))-initialangle)
  
def transform_mirror(angle,coodr,start,fin):
    N,M=np.shape(angle)
    S=np.zeros_like(angle)
    angle[coord-1:N-1]=angle[0:coord][::-1]
    for i in range(start,fin,1):
        angle[coord-1:N,i]=angle[coord-1:N,i]*(-1)+2*angle[coord-1,i]
        angle[:,i]=angle[:,i]-(angle[coord,i])
        for pp in range(0,len(angle[:,i]),1):
            if angle[pp,i]==np.amax(angle[:,i]):
                Nbiggest=pp          
        for pp in range(0,len(angle[:,i]),1):
            if angle[pp,i]==np.amin(angle[:,i]):
                Nminest=pp
        
        for pp in range(Nbiggest,len(angle[:,i]),1):
            if (angle[pp,i])*(angle[pp+1,i])<=0:
                Nmin1=pp
                break
                
        for pp in range(Nminest,0,-1):
            if (angle[pp,i])*(angle[pp-1,i])<=0:
                Nmin2=pp
                break
        angle[Nmin1:,i]=angle[:Nmin2,i]=0
        
        for j in range(0,len(angle[:,i]),1):
            if j!=coord:
                S[j,i]=-angle[j,i]/((coord-j)/(abs(coord-Nmin2)))
        S[coord,i]=(S[coord-1,i]+S[coord+1,i])/2

    '''
def testfunc():
    N=1024
    angleS=np.zeros((1024,1024))
    anglef=np.zeros((1024,1024))
    angleSdely=np.zeros((1024,1024))

    Stest=np.zeros(N)
    ftest=np.zeros(N)
    Stestdely=np.zeros(N)
    for i in range(0,N,1):
        Stest[i]= ((i-int(N/2))/int(N/2))**3 * exp(-40*((i-int(N/2))/int(N/2))**2)
    #Stest[0:int(N/2)]=-Stest[int(N/2):N][::-1]
    for i in range(0,N,1):
        Stestdely[i]= Stestdely[i]=sqrt(pi/100000)*exp(-100000*((i-int(N/2))/int(N/2))**2)+0.03*sqrt(pi/3000)*exp(-3000*((i-int(N/2))/int(N/2))**2)

    for i in range(int(N/2),N,1):
        ftest[i]= sqrt(40/pi)*(((i-int(N/2))/int(N/2))**2 - 1/80) * exp(-40*((i-int(N/2))/int(N/2))**2)
    ftest[0:int(N/2)]=ftest[int(N/2):N][::-1]
    for i in range(0,400,1):
        angleS[:,i]=Stest
        anglef[:,i]=ftest
        angleSdely[:,i]=Stestdely


def tetadelnay(angle,coodr,strt,fin):
    N,M=np.shape(angle)
    S=np.zeros_like(angle)
    resultrad=np.zeros((np.shape(S)[0],))
    coord1=coord-1
    angle[coord1:N-1]=angle[0:coord][::-1]
    for i in range(strt,fin,1):
        for pp in range(0,len(angle[:,i]),1):
            if angle[pp,i]==np.amax(angle[:,i]):
                Nbiggest=pp 
                break
            
        for pp in range(Nbiggest+1,len(angle[:,i]),1):
            if angle[pp,i]==np.amax(angle[:,i]):
                Nminest=pp
        
        for pp in range(Nminest,len(angle[:,i]),1):
            if (angle[pp,i])*(angle[pp+1,i])<=0:
                Nmin1=pp
                break
                
        for pp in range(Nbiggest,0,-1):
            if (angle[pp,i])*(angle[pp-1,i])<=0:
                Nmin2=pp
                break
        angle[Nmin1:,i]=angle[:Nmin2,i]=0
        angle[:,i]=angle[:,i]-np.amin(angle[coord1-100:coord1+100,i])
        angle=angle*(angle>0)
        for j in range(Nmin2,Nmin1,1):
            if j!=coord1:
                S[j,i]=angle[j,i]/(abs(coord1-j)/(abs(coord1-Nmin2)))
        S[coord1,i]=(S[coord1-1,i]+S[coord1+1,i])/2
        resultrad[i]=Nmin2

def convert_from_origin():
    imax=329
    k=0
    Aorigin=np.zeros((329,656))
    for k in range(0,656,1):
        for i in range (0,imax,1):
            Aorigin[i,k]=A[i+imax*k,2]
    Aorigin=np.rot90(Aorigin)


'''
yyy=S[Nmin2:1170,qwe]
xxx=np.arange(0,1170-Nmin2,1)
xxx=2*xxx/(1170-Nmin2)-1
plt.plot(xxx,yyy)

dx=np.diff(xxx)
dy=np.diff(yyy)
deriv=dy/dx
plt.plot(xxx[1:],deriv)

deltax=xxx[int(len(xxx)/2)+1]-xxx[int(len(xxx)/2)+7]
deltay=deriv[int(len(xxx)/2)+1]*deltax

100*deltay/np.amax(yyy) 
100*deltay/yyy[int(len(xxx)/2)+7]


'''
'''
summa=0
phi=np.zeros_like(result0)
for i in range (512,1024,1):
    for r in range(i,650,1):
        try:
            summa=summa+field[r,50]*(10**6)*result0[r,50]*((512-i)/650)*sqrt(1/(((512-r)/650)**2-((512-i)/650)**2))/650
        except:
            pass
    phi[i,50]=5.24*10**(-17)*((808*10**(-7))**2)*(summa)
    summa=0
phi[0:512,50]=phi[512:1024,50][::-1]
'''
'''
anglemax=list()
for i in range(0,512,1):
    iii=np.amax(phiSim[:,i])
    anglemax.append(iii)
anglemaxnp=np.array(anglemax)  
 
plt.plot(phiSim[512,:400],label='φ(y$_{angle})$, reference',linewidth = 2, color='black')
plt.plot(angle20[512,:400],label='φ(y$_{angle})$, 20x20 window',linewidth = 2, color='red')
plt.plot(angle50[512,:400],label='φ(y$_{angle})$, 50x50 window',linewidth = 2, color='#E67E22')
plt.plot(angle100[512,:400],label='φ(y$_{angle})$, 100x100 window',linewidth = 2,color='#9B59B6')
plt.plot(angle10016[512,:400],label='φ(y$_{angle})$, 100x15 window',linewidth = 2, color='#28B463')
plt.plot(anglemaxnp[:400]/4,'--',color='black',label='25% of φ(y) maximum value',linewidth = 2)
plt.grid()
plt.xlabel('normalized coordinate z/R')
plt.ylabel('φ, rad')
plt.legend()
plt.savefig('K:\\Oscill.pdf',dpi=1000,bbox_inches='tight')
 
  '''  
