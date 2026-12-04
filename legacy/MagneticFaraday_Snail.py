# -*- coding: utf-8 -*-
"""
Created on Tue Dec 11 16:13:48 2018

@author: Юрий
"""
import math
from math import sqrt, pi, log, cos, sin, exp
import numpy as np

#matplotlib.use('Qt5Agg',warn=False, force=True)
import matplotlib.pyplot as plt 
#%matplotlib inline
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
from skimage import io, color
from skimage.transform import resize
import scipy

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

def findSknownaxis1(angle1,xstart,xfinish,axis,resultrad, Phase, shift='No_Shift'):
    
    Nmiddle=axis
    S=np.zeros_like(angle1)
    S1=np.zeros_like(angle1)
    N,M=angle1.shape
    Sright=np.zeros_like(angle1)
    Sleft=np.zeros_like(angle1)    
    Sleft1=np.zeros_like(Sleft)
    Sright1=np.zeros_like(Sright)
    Phase=cv2.blur(Phase,(11,11))

    for qwe in range(xstart,xfinish,-1):
        try:
            print(qwe)
            S[50:len(S)-50,qwe]=angle1[50:len(S)-50,qwe]
            if shift=='Uniform_Shift':
                S[:,qwe]=S[:,qwe]-S[Nmiddle,qwe]
            if shift=='Phase_Shift':
                S[:,qwe]=S[:,qwe]-S[Nmiddle,qwe]*(Phase[:,qwe]/(Phase[Nmiddle,qwe]))**16
                print('phase_shifting...')
                
            if shift=='Gauss_Shift':
                x=np.arange(1024)
                Gaus=gaussian(x, 512, 1)
                S[:,qwe]=S[:,qwe]-S[Nmiddle,qwe]*(Gaus[:]/(Gaus[Nmiddle]))
                print('phase_shifting...')
                
            if shift=='line_through_zero':
                a=2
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
                a=2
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
                            
            for i in range(N-1,Nmiddle,-1):
                if resultrad[i,qwe]==1:
                    Nmin1=i
                    break         

            #Nmin1=1023
            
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
    return(S1,Sleft,Sleft1,Sright,Sright1,_)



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


def PALS_routine(pathto):
    A=PI.ReadIdeaFile(pathto+'Phase.txt')
    um.save_image(A,pathto+'PhaseNoSym.png')
    um.show_new_image(A,1)
    
    sh1,sh2=np.shape(A)
    A=A-np.mean(A[sh1-100:sh1,sh2-100:sh2])
    A=-A

    A=A*(A>0)
    A=(cv2.blur(A,(10,10)))
    A=A*Mask
    um.show_new_image(A,1)
    um.save_image(A,pathto+'NormPhase.png')
                
    return(A)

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

    A=PALS_routine(pathto)
    um.show_new_image(A,1)

    width,height=np.shape(A)


    B=A
    D=A
    
    um.save_image(B,pathto+'PhaseMirrAF1.png')
    np.savetxt(pathto+'PhaseMirrAF1.dat', B)

    B=PI.linear_density(B) 

    um.save_image(B,pathto+'LineardensMirrAF1.png')
    np.savetxt(pathto+'LineardensMirrAF1.dat', B)

    N,M=np.shape(D)

    #D[:10,:]=D[1014:,:]=0
    resultshape=D>0.1
    um.show_new_image(resultshape,1)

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
           
    return(D,B,resultshape,resultradcont)
    
def GetPolarImages_old(pathto,name):
    image=Anglefft.load_image(pathto+str(name)+'.png')
    imageref=Anglefft.load_image(pathto+str(name)+'ref.png')  
    imagerefshifted=np.zeros_like(imageref)
    imagerefshifted[:,1:]=imageref[:,:-1]
    print(np.amax(image)/np.amax(imagerefshifted))
    print('you probably want to change brigntness, yes?')
    image=image*(np.mean(imagerefshifted[0:600,0:100])/np.mean(image[0:600,0:100]))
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
    print(np.mean(imageref[10:1000,600:1000])/np.mean(image[10:1000,600:1000]))
    image=image*(np.mean(imageref[10:1000,600:1000])/np.mean(image[10:1000,600:1000]))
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

    
    pathto='K:\\Work\\PALS\\snails\\53053\\'
    Mask1=io.imread(pathto+'53053-crop_inter\\53053_2(3x3mm)(819x819px)_big_mask.bmp')
    Mask1=color.rgb2gray(Mask1)
    Mask=(Mask1>0.5)
    name='53053_2(3x3mm)(819x819px)'
    

    #D,B,resultshape,resultradcont=Density_Full(pathto,0,512,0,False)
    
    um.show_new_image(B,1)
    
    image,imageref=GetPolarImages(pathto+'53053-crop_inter\\',name)
    um.show_new_image(image,1)

    gamma1=find_gamma(image,imageref,150,30)
    um.show_new_image(gamma1,1)
    

    initialangle=-1.53589

    angle=(-np.arccos(gamma1*np.cos(initialangle))-initialangle)
    #angle=angle-np.mean(angle[500:1250,750:1000])
    um.show_new_image(angle[:,:],1)
    '''
    initialangle=0.0349066
    angle=(np.arcsin(gamma1*sin(initialangle))-initialangle)
    #angle=np.fliplr(angle)
    um.show_new_image((angle)[186:1400,927:1663],1)
    '''
    angle1=angle
    angle1=angle1*Mask
    um.show_new_image(angle1[:,:],1)
    
    resultshape=D>1
    resultdown=D#*(resultphase>0.05) #resultphase1=ASim*np.amax(resultphase)/np.amax(ASim)
    resultup=angle1#*(result>0.01)
    resultup=cv2.resize(resultup,np.shape(resultdown))
    N,M=np.shape(resultdown)

    plt.imshow(resultup[:,:],cmap=My_Colormaps.my_inv)
    cbar=plt.colorbar()

    plt.imshow(resultdown[:,:],cmap=My_Colormaps.my_inv)
    cbar=plt.colorbar()
    
    field=np.zeros_like(resultup)

    for i in range(0,N):
        for j in range(0,M):
            if resultdown[i,j]!=0:
                field[i,j]=( (1.7*10**3/(808e-7))*resultup[i,j]/resultdown[i,j] )/ 1e6

    #um.show_new_image(field,1)
    field=field*(field<10)
    field=field*(field>-10)
    #field=cv2.blur(field,(5,5))
    #um.show_new_image(field[:,15:],1)
    Mask1=resize(Mask1, np.shape(field))
    
    #field[512:1024]=-field[512:1024]
    plt.imshow(field[:,:]*Mask1,cmap=My_Colormaps.my_inv)
    cbar=plt.colorbar()
    
    field1=field*resultshape
    
    plt.imshow(field1[:,:]*Mask1,cmap=My_Colormaps.my_inv)
    cbar=plt.colorbar()

    return(field)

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
    
    plt.plot(np.roll(field,-0,axis=0)[512-100:512+100,70])
    plt.plot(field1[512-100:512+100,70],'r')
    plt.savefig(pathto+'fields at 100_close.png',dpi=300,bbox_inches='tight')
    plt.close()
    
    plt.plot(np.roll(field,-0,axis=0)[:,100])
    plt.plot(field1[:,100],'r')
    plt.savefig(pathto+'fields at 100.png',dpi=300,bbox_inches='tight')
    plt.close()
    
    plt.plot(np.roll(angle1,-0,axis=0)[:,70])
    plt.plot(phiSim[:,70]*500,'r')
    plt.savefig(pathto+'angle at 100.png',dpi=300,bbox_inches='tight')
    plt.close()
    
    plt.plot(np.roll(result0,-0,axis=0)[:,100])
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
    
    
    
def totalCurrent(field,resultradcont):
    resultrad=resultradcont
    field=fieldSim*100
    circ=np.zeros_like(field)
    circderiv=np.zeros_like(field)
    N,M=np.shape(field)
    totcurinver=np.zeros((1024,))
    totcurdirect=np.zeros((1024,))
    
    for i in range (0,400,1):
        for jj in range(N-1,int(N/2),-1):
            if resultrad[jj,i]==True:
                Nmin1=jj
                break
        for jj in range(0,int(N/2),1):
            if resultrad[jj,i]==True:
                Nmin2=jj
                break
        print('i=',i)
        for k in range(0,int((Nmin1-Nmin2)/2),1):
            print('k=',k)
            circ[k,i]=(2*pi*k*3.6*10**(-6)*field[512+k,i])/(1.25*10**(-6))
        r=np.arange(0,int((Nmin1-Nmin2)/2),1)
        circderiv[0:int((Nmin1-Nmin2)/2)-1,i] = np.diff(circ[0:int((Nmin1-Nmin2)/2),i])/np.diff(r)
    
    for i in range (0,400,1):
        for jj in range(N-1,int(N/2),-1):
            if resultrad[jj,i]==True:
                Nmin1=jj
                break
        for jj in range(0,int(N/2),1):
            if resultrad[jj,i]==True:
                Nmin2=jj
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
                print("-",Nlevgran,Npravgran, circ[Nlevgran,i]-circ[Npravgran,i])

            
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
                print('+',Nlevgran,Npravgran, circ[Nlevgran,i]-circ[Npravgran,i])  

            if state==0 and Npravgran!=int((Nmin1-Nmin2)/2)-2:
                temp2=temp2+abs(circ[Nlevgran,i]-circ[Npravgran,i])
                state=5
                print('+',Nlevgran,Npravgran, circ[Nlevgran,i]-circ[Npravgran,i])  
                
       
        totcurinver[i]=temp1
        totcurdirect[i]=temp2
                     
            
    um.show_new_image(circ,1)
    
    return(circ)

def curDens(field,resultrad):
    circrad=np.zeros_like(field)
    circz=np.zeros_like(field)

    N,M=np.shape(field)
    fieldpor=np.zeros_like(field)
    fieldpoz=np.zeros_like(field)
    fielddelr=np.zeros_like(field)
    field=fieldSim*100
    totcurdir=np.zeros((1024,))
    totcurinv=np.zeros((1024,))
    for i in range(0,150,1):
        for jj in range(N-1,int(N/2),-1):
            if resultrad[jj,i]==True:
                Nmin1=jj
                break
        for jj in range(0,int(N/2),1):
            if resultrad[jj,i]==True:
                Nmin2=jj
                break
        r=np.arange(0,int(abs(Nmin2-Nmin1)/2),1)*3.6*10**(-6)    
        fieldpor[512:512+int(abs(Nmin2-Nmin1)/2)-1,i] = np.diff(field[512:512+int(abs(Nmin2-Nmin1)/2),i])/np.diff(r)

    for i in range(0,150,1):
        for jj in range(N-1,int(N/2),-1):
            if resultrad[jj,i]==True:
                Nmin1=jj
                break
        for jj in range(0,int(N/2),1):
            if resultrad[jj,i]==True:
                Nmin2=jj
                break
        r=np.arange(0,int(abs(Nmin2-Nmin1)/2),1)*3.6*10**(-6)    
        fielddelr[512:512+int(abs(Nmin2-Nmin1)/2),i] = (field[512:512+int(abs(Nmin2-Nmin1)/2),i])/(r)
    fielddelr[512,:] = fielddelr[513,:]
        
    maxrad=0
    for i in range(0,150,1):
        for jj in range(N-1,int(N/2),-1):
            if resultrad[jj,i]==True:
                Nmin1=jj
                break
        for jj in range(0,int(N/2),1):
            if resultrad[jj,i]==True:
                Nmin2=jj
                break
        if int(abs(Nmin2-Nmin1)/2)>maxrad:
            maxrad=int(abs(Nmin2-Nmin1)/2)  
    
    
    for i in range(512,512+maxrad,1):
        for jj in range(1,400,1):
            if resultrad[i,jj]==True:
                MinZ=jj
                break
        for jj in range(MinZ+1,400,1):
            if resultrad[i,jj]==True:
                MaxZ=jj
                break    
        z=np.arange(0,int(abs(MaxZ-MinZ)),1)*3.6*10**(-6)    
        fieldpoz[i,:int(abs(MaxZ-MinZ))-1] = np.diff(field[i,:int(abs(MaxZ-MinZ))])/np.diff(z)
    
    for i in range(0,150,1):
        for k in range(512,512+maxrad,1):
            circz[k,i]=fieldpor[k,i]+fielddelr[k,i]

    for i in range(0,150,1):
        for k in range(512,512+maxrad,1):
            circz[k,i]=(fieldpor[k,i]+fielddelr[k,i])/(1.25*10**(-6))
    
    circz[:512,:]=circz[512:,:][::-1]
    
    for i in range(0,150,1):
        for k in range(512,512+maxrad,1):
            circrad[k,i]=(fieldpoz[k,i])/(1.25*10**(-6))
    circrad[:512,:]=circrad[512:,:][::-1]
        
    fullcurr=np.sqrt(circz**2+circrad**2)*np.sign(circz)

    plt.imshow(abs(cv2.blur(fullcurr,(10,10)))*((cv2.blur(fullcurr,(10,10)))>0),cmap=My_Colormaps.my_inv)
    cbar=plt.colorbar()
    fullcurr=cv2.blur(fullcurr,(10,10))
    
    for i in range(0,150,1):
        for jj in range(N-1,int(N/2),-1):
            if resultrad[jj,i]==True:
                Nmin1=jj
                break
        for jj in range(0,int(N/2),1):
            if resultrad[jj,i]==True:
                Nmin2=jj
                break
        temp1=0
        for k in range(512,512+int(abs(Nmin1-Nmin2)/2),1):
            temp1=temp1+2*pi*fullcurr[k,i]*(fullcurr[k,i]>0)*(k-512)*3.6*10**(-6)*3.6*10**(-6)
        totcurdir[i]=temp1
        
        temp2=0
        for k in range(512,512+int(abs(Nmin1-Nmin2)/2),1):
            temp2=temp2+2*pi*fullcurr[k,i]*(fullcurr[k,i]<0)*(k-512)*3.6*10**(-6)*3.6*10**(-6)
        totcurinv[i]=temp2
            
    
    return(circz,circrad)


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


plt.imshow(A,cmap=My_Colormaps.my_inv,extent=[0,721,-1868,1868])
plt.locator_params(axis='x', nbins=2)
plt.xlabel('y, мкм',fontsize='medium')
plt.ylabel('x, мкм',fontsize='medium')
cbar=plt.colorbar(shrink=0.7, aspect=20)
plt.savefig(pathto+'Inerferorgam+0.1Phaselevel',dpi=300,bbox_inches='tight')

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