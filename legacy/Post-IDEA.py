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
def ReadIdeaFile(infilename):
    A = np.loadtxt(infilename, unpack=True)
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
    B=(A*10e14)/(4.49*2*pi*808e-7)
    #show_new_image(B)
    return(B)
def density(A,R):
    for i in range(0,len(A),1):
        A[i]=A[i]*10e14/(4.46*(808e-7)*R)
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
    
def calculus_abel_right(D,NmaxGiven,N,M,method):
    result=np.zeros((N,M))
    for qwe in range(1800,1400,-1):
        S=D[:,qwe]
        
        for pp in range(0,len(S),1):
            if S[pp]==np.amax(S):
                Nmin=pp
        
        Nmax=NmaxGiven
        
        if NmaxGiven==-2:
            Nmax=Nmin+800
            
        if NmaxGiven==-1:
            Nmax=len(S)-1000
            for dd in range(Nmin,len(S),1):
                if S[dd]<0.1*S[Nmin]:
                    Nmax=dd
                    break
        if (Nmax>len(S)):
            Nmax=len(S)-100
            
        if ((Nmax-Nmin)>int(N/2)):
            Nmax=int(N/2)+Nmin-1
            
        if method==1:
            S=D[Nmin:Nmax:1,qwe]
            f = [None] *(int((Nmax-Nmin)))
            f=linear_consideration(S,f,Nmin,Nmax)
            f=density(f,(Nmax-Nmin)*6/10000)
            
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
            f=linear_consideration_mod(S,f,Nmin,Nmax) 
            f=density(f,(Nmax-Nmin)*6/10000)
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
                try:
                    Bapp,app=Gegenberg_approx(S,20)
                    f=Gegenberg_abel(Bapp,S,20)
                    f=density(f,(Nmax-Nmin)*6/10000)
                    ff=np.zeros_like(f)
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
                    Bapp,app=Gegenberg_approx(S,20)
                    f=Gegenberg_abel(Bapp,S,20)
                    f=density(f,(Nmin)*6/10000)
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
    for qwe in range(M-1,-1,1500):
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

            f=linear_consideration(S,f,Nmax,Nmin)
            f=density(f,(Nmin-Nmax)*6/10000)
            try:
                result[(int(N/2)-(Nmin-Nmax)):int(N/2):1,qwe]=f[::-1]
                result[int(N/2):(int(N/2)+(Nmin-Nmax)):1,qwe]=f
            except:
                print('process ended with error on',qwe,'line')
                break
            
        if method==2:  
            S=D[Nmax:Nmin:1,qwe]
            f=linear_consideration_mod(S,f,Nmax,Nmin) 
            f=density(f,(Nmin-Nmax)*6/10000)
            try:
                result[(int(N/2)-(Nmin-Nmax)):int(N/2):1,qwe]=f[::-1]
                result[int(N/2):(int(N/2)+(Nmin-Nmax)):1,qwe]=f
            except:
                print('process ended with error on',qwe,'line')
                break
 
    return(result)
    
def linear_consideration(S,f,Nmin,Nmax):
    for i in range ((Nmax-Nmin)-1,-1,-1):    
        summa=0
        for k in range (i+1,(Nmax-Nmin),1):
            summa=summa+2*(sqrt((1+k)**2-(i)**2)-sqrt(k**2-(i)**2))*f[k]
        f[i]=(1/(2*(sqrt((i+1)**2-(i)**2)-sqrt((i)**2-(i)**2))))*((Nmax-Nmin)*S[i]-summa)
    return(f)

    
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
    
def make(pathto,areNANs):  
    A2=ReadIdeaFile(pathto+'BrohHard.dat')
    A3=ReadIdeaFile(pathto+'DCT.dat')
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
            if math.isfinite(A2[i,j])==False:
                A[i,j]=A3[i,j]
            else:
                A[i,j]=(A3[i,j]+A1[i,j])/2
    A4=cv2.blur(A,(10,10))
    A=cv2.blur(A2,(10,10))  
    
    if areNANs==True:
        left,right,upper,bottom=findwheretocut(A)
        B=A[upper:bottom,left:right]
        D=A[upper:bottom,left:right]
    else:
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
    result=calculus_abel_right(D,1500,N,M,3) #-1 instead of 850 to select auto mode
    result = cv2.blur(result,(5,5))
    save_image(result,pathto+'Real_Dens_right3.png')

    result1=calculus_abel_right(D,1500,N,M,2) #-1 instead of 850 to select auto mode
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