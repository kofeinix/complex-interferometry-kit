# -*- coding: utf-8 -*-
"""
Created on Tue Nov 17 11:05:51 2020

@author: Юрий
"""
#%matplotlib inline
import Post_IDEA as PI
import UsefulMini as um
import matplotlib.pyplot as plt 
import My_Colormaps
import numpy as np
import cv2
from PIL import Image, ImageDraw 
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from math import pi
import matplotlib.cm as cm 

def find_axis(A):
    N,M=np.shape(A)
    Axis=list()
    Error=list()
    Error1=list()
    Error2=list()
    Error3=list()
    RealAxis=list()
    
    
    xmin=0
    xmax=np.amin(np.shape(A)) - 10
    
    
    for qwe in range(xmin,xmax,1):
        try:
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
        except:
            pass
        
    for qwe in range(xmin,xmax,1):
        try:
            S=A[:,qwe]        
            pcterror=0.7*np.amax(S)
            for pp in range(0,len(S)-1,1):
                if ((S[pp]-pcterror)<0 and (S[pp+1]-pcterror)>0) or ((S[pp]-pcterror)>0 and (S[pp+1]-pcterror)<0):
                    Nlft=pp
                    break
            for pp in range(len(S)-2,Nlft+50,-1):
                if ((S[pp]-pcterror)<0 and (S[pp+1]-pcterror)>0) or ((S[pp]-pcterror)>0 and (S[pp+1]-pcterror)<0):
                    Nrght=pp
                    break
            Nmin1=int((Nlft+Nrght)/2)
            Error1.append(Nmin1)
    
            #A[Nmin:Nmin+min(Nmin,np.shape(A)[0]-Nmin),qwe]=A[Nmin-min(Nmin,np.shape(A)[0]-Nmin):Nmin,qwe][::-1]
            #A[Nmin-min(Nmin,np.shape(A)[0]-Nmin):Nmin,qwe]=A[Nmin:Nmin+min(Nmin,np.shape(A)[0]-Nmin),qwe][::-1]
        except:
            pass

    for qwe in range(xmin,xmax,1):
        try:
            S=A[:,qwe]        
            pcterror1=0.3*np.amax(S)
            for pp in range(0,len(S)-1,1):
                if ((S[pp]-pcterror1)<0 and (S[pp+1]-pcterror1)>0) or ((S[pp]-pcterror1)>0 and (S[pp+1]-pcterror1)<0):
                    Nlft=pp
                    break
            for pp in range(len(S)-2,Nlft+50,-1):
                if ((S[pp]-pcterror1)<0 and (S[pp+1]-pcterror1)>0) or ((S[pp]-pcterror1)>0 and (S[pp+1]-pcterror1)<0):
                    Nrght=pp
                    break
            Nmin2=int((Nlft+Nrght)/2)
            Error2.append(Nmin2)
        except:
            pass
        
    for qwe in range(xmin,xmax,1):
        try:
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
            Error3.append(Nmin)
        except:
            pass

    for qwe in range(0,len(Axis),1):
        Error.append(max(abs(Axis[qwe]-Error1[qwe]),abs(Axis[qwe]-Error2[qwe]),abs(Error1[qwe]-Error2[qwe]), abs(Error1[qwe]-Error3[qwe]), abs(Axis[qwe]-Error2[qwe]),
                         abs(Axis[qwe]-Error3[qwe]), abs(Error2[qwe]-Error3[qwe]),))
        print(qwe, Nmin)
        
    for qwe in range(0,len(Axis),1):
        RealAxis.append(int((Axis[qwe]+Error1[qwe]+Error2[qwe]+Error3[qwe])/4))
        print(qwe, Nmin)
        
        
    return(RealAxis,Error)


    
def fitto1024(array,mode):
    N,M=np.shape(array)
    if N%2==1:
        array=array[1:,:]
        N=N-1
    if M%2==1:
        array=array[:,1:]
        M=M-1
    if mode=='0':
        array1024=np.zeros((1024,1024))
    if mode=='1':
        array1024=np.ones((1024,1024))
    dN=1024-N
    dM=1024-M
    
    if dN<0:
        array=array[-int(dN/2):N+int(dN/2),:]
    if dM<0:
        array=array[:,-int(dM/2):M+int(dM/2)]  
    
    N,M=np.shape(array)
    dN=1024-N
    dM=1024-M
    
    array1024[int(dN/2):1024-int(dN/2),int(dM/2):1024-int(dM/2)]=array
    

    return(array1024)

cm1 = LinearSegmentedColormap.from_list("MyCmapName",[(141/255,29/255,126/255), (1/255,124/255,189/255),(0/255,168/255,120/255), (255/255,238/255,112/255),(252/255,129/255,0/255)],  N=50)
#cm1 = LinearSegmentedColormap.from_list("MyCmapName",['lightblue','b','red','darkred'],  N=50)
cm1_listed=cm1(np.linspace(0, 1, 256))
cm1_listed[:1, :] = np.array([1, 1, 1, 1])
newcm1 = ListedColormap(cm1_listed)
used_colormap=newcm1
              
#My_Colormaps.my_inv
def plot_phase(A, text, name):
    plt.imshow(A,extent=[0,1024*3/1000,-512*3/1000,512*3/1000],cmap=cm.jet, vmax=20)
    cbar=plt.colorbar()
    plt.xlabel('z, mm',fontsize=26)
    plt.tick_params(axis='x', which='major', labelsize=24)
    plt.tick_params(axis='y', which='major', labelsize=24)
    plt.ylabel('y, mm',fontsize=26)
    plt.title(text+name+'ns', fontsize=26)
    cbar.set_label('rad/2$\pi$', labelpad=-50, y=1.06, rotation=0)
    plt.savefig(pathto+text+name+'ns.png',dpi=500,bbox_inches='tight')
    plt.close()
    return()

def plot_dens(R, text, name):
    plt.imshow(R,extent=[0,1024*3/1000,-512*3/1000,512*3/1000],cmap=cm.jet, vmin=0, vmax=2e19)
    cbar=plt.colorbar()
    plt.xlabel('z, mm',fontsize=26)
    plt.tick_params(axis='x', which='major', labelsize=24)
    plt.tick_params(axis='y', which='major', labelsize=24)
    plt.ylabel('y, mm',fontsize=26)
    plt.title(text+name+'ns', fontsize=26)
    cbar.set_label('cm$^{-3}$', labelpad=-40, y=1.08, rotation=0)
    plt.savefig(pathto+text+name+'ns.png',dpi=500,bbox_inches='tight')
    plt.close()
    return()


def MSU_routine(pathto, name, side, border):

    A=PI.ReadIdeaFile(pathto+name+'.txt')
    #=A[1:,1:]


    A=A-np.mean(A[0:100,100:300])
    #if np.mean(A[200:700,200:600])<-0.5:
    #A=-A
        
    A=A*(A>0)
    A[:,:200]=0
    A[:,650:]=0
    A=(cv2.blur(A,(10,10)))
    A=(cv2.blur(A,(10,10)))
    
    #plt.imshow(A[:,:],cmap=My_Colormaps.my_inv)
    #cbar=plt.colorbar()
    #plt.close()
    #A_back=PI.ReadIdeaFile(pathto+'Phase'+name+side+'.txt')
    
    #A_back=A_back-np.mean(A_back[0:500,np.shape(A_back)[1]-200:np.shape(A_back)[1]])
    #A_back=-A_back
    #A_back=A_back*(A_back>0)
    #A_back=(cv2.blur(A_back,(10,10)))
    #A_back=(cv2.blur(A_back,(10,10)))


    #A[:,600:]=0
    '''img= Image.open(pathto+'mask_'+name+side+'.png')  
    img = np.array(img)  
    binarr = np.where(img>128, 255, 0)
    Mask=-(binarr[:,:,3]/255-1)
    Mask=Mask[1:,1:]
    for i in range(0, np.shape(Mask)[1], 1):
        for k in range(np.shape(Mask)[1]-1, 0 , -1):
            if Mask[i,k]==0:
                Mask[i,:k]=0
                break'''
        
    '''A=A*Mask
    #A_back=A_back*Mask
    
    A_sum=A#+A_back'''

    #RealAxis,Error=find_axis(A)
    #plt.imshow(cv2.addWeighted(A_sum[:,600], 1, (20*(1-Mask)).astype(float), 1, 0),cmap=My_Colormaps.my_inv, vmax=3)
    #cbar=plt.colorbar()
    #plt.imshow(A, cmap=My_Colormaps.my_inv, vmax=3)
    #plt.errorbar(np.arange(len(RealAxis)),RealAxis,yerr=Error)
    #plt.savefig(pathto+'phase+axis'+name+side+'.png',dpi=500,bbox_inches='tight')
    #plt.close()
    
    #PredefinedAxis_left=500#int(np.mean(RealAxis[200:400]))
    PredefinedAxis=430#int(np.mean(RealAxis[200:400]))
    A=np.roll(A,int((np.amax(np.shape(A))/2)-PredefinedAxis),axis=0)

    #A_sum=np.roll(A_sum,int((np.amax(np.shape(A_sum))/2)-PredefinedAxis),axis=0)
    #Mask=np.roll(Mask,int((np.amax(np.shape(A_sum))/2)-PredefinedAxis),axis=0)

    #A_front=np.roll(A,int((np.amax(np.shape(A))/2)-PredefinedAxis_left),axis=0)
    #Mask_front=np.roll(Mask,int((np.amax(np.shape(A))/2)-PredefinedAxis_left),axis=0)
    #Mask_front[:,550:]=1
    
    #PredefinedAxis_right=513#int(np.mean(RealAxis[600:700]))
    #A_back=np.roll(A_back,int((np.amax(np.shape(A_back))/2)-PredefinedAxis_right),axis=0)
    #Mask_back=np.roll(Mask,int((np.amax(np.shape(A))/2)-PredefinedAxis_right),axis=0)
    #Mask_back[:,:550]=1
    
    #Mask_sum_shift=np.zeros_like(Mask_front)
    #Mask_sum_shift[:,:550]=Mask_front[:,:550]
    #Mask_sum_shift[:,550:]=Mask_back[:,550:]

    A=fitto1024(A,'0')
    #A_sum=fitto1024(A_sum,'0')
    #Mask=fitto1024(Mask,'0')
    #Mask_front=fitto1024(Mask_front,'1')
    #A_back=fitto1024(A_back,'0')
    #Mask_back=fitto1024(Mask_back,'1')
    #Mask_sum_shift=fitto1024(Mask_sum_shift,'1')
    '''
    A_front=np.fliplr(A_front)
    Mask_front=np.fliplr(Mask_front)
    A_back=np.fliplr(A_back)
    Mask_back=np.fliplr(Mask_back)
    Mask_sum_shift=np.fliplr(Mask_sum_shift)
    A_sum_shift=A_front+A_back
    '''
    axis=512
    A_up_to_down=np.copy(A)
    A_up_to_down[512:1024,:]=A_up_to_down[1:513,:][::-1]
    #Mask_up_to_down=np.copy(Mask)
    #Mask_up_to_down[512:1024,:]=Mask_up_to_down[1:513,:][::-1]
    
    A_down_to_up=np.copy(A)
    A_down_to_up[1:513,:]=A_down_to_up[512:1024,:][::-1]
    #Mask_down_to_up=np.copy(Mask)
    #Mask_down_to_up[1:513,:]=Mask_down_to_up[512:1024,:][::-1]

    Amean=((A_up_to_down+A_down_to_up)*(A_down_to_up>0)*(A_up_to_down>0)) /2
    #Mask_mean=(Mask_up_to_down+Mask_down_to_up)>1
    #Amean=Amean*Mask_mean
    
    plot_phase(A_up_to_down, 'Phase from upper part at ', name)
    #np.savetxt(pathto+'phase+ud'+name+side+'.dat', A_up_to_down)
    
    
    plot_phase(A_down_to_up, 'Phase from lower part at ', name)
    #np.savetxt(pathto+'phase+du'+name+side+'.dat', A_down_to_up)
    
    
    plot_phase(Amean, 'Phase - mean at ', name)
    #np.savetxt(pathto+'phase+mean'+name+side+'.dat', Amean)

    
    result_up_to_down,_,_,_=PI.calculus_abel_msu(A_up_to_down,512,border,1024,1024,method,800,200)
    result_down_to_up,_,_,_=PI.calculus_abel_msu(A_down_to_up,512,border,1024,1024,method,800,200)
    result_mean,_,_,_=PI.calculus_abel_msu(Amean,512,border,1024,1024,method,900,100)
    result_up_to_down=cv2.blur(result_up_to_down,(5,5))
    result_down_to_up=cv2.blur(result_down_to_up,(5,5))
    result_mean=cv2.blur(result_mean,(5,5))


    plot_dens(result_up_to_down, 'Density from upper part at ', name)
    plot_dens(result_down_to_up, 'Density from lower part at ', name)
    plot_dens(result_mean, 'Density - mean at ', name)
    
    #np.savetxt(pathto+'density_up_to_down_'+name+side+'.dat', result_up_to_down)
    #np.savetxt(pathto+'density_down_to_up_'+name+side+'.dat', result_down_to_up)
    #np.savetxt(pathto+'density_mean_'+name+side+'.dat', result_mean)
 
    return()


for i in (2.5, 5, 10, 15):
    name=str(i)
    pathto='K:\\Work\\MSU\\Gas_jet_interf\\1\\'
    side='Left'
    method=1
    border='BORDER'
    MSU_routine(pathto, name, side, border)    

        
