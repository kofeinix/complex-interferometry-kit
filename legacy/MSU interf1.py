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
from os import listdir
from os.path import isfile, join

    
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
cm1_listed[:8, :] = np.array([1, 1, 1, 1])
newcm1 = ListedColormap(cm1_listed)
used_colormap=newcm1
              
#My_Colormaps.my_inv
def plot_phase(A, text, name):
    hi, wi = np.shape(A)
    plt.imshow(A,extent=[0, wi * 1.2/1000,-int(hi/2)*1.2/1000,int(hi/2)*1.2/1000],cmap=used_colormap)
    cbar=plt.colorbar()
    plt.xlabel('z, mm',fontsize=26)
    plt.tick_params(axis='x', which='major', labelsize=24)
    plt.tick_params(axis='y', which='major', labelsize=24)
    plt.ylabel('y, mm',fontsize=26)
    plt.title(text+name+' atm', fontsize=26)
    cbar.set_label('rad/2$\pi$', labelpad=-50, y=1.06, rotation=0)
    plt.savefig(path + text + name+' atm.png',dpi=500,bbox_inches='tight')
    plt.close()
    return()

def plot_dens(R, text, name):
    hi, wi = np.shape(R)
    plt.imshow(R,extent=[0, wi * 1.2/1000,-int(hi/2)*1.2/1000,int(hi/2)*1.2/1000],cmap=used_colormap, vmin=0)
    cbar=plt.colorbar()
    plt.xlabel('z, mm',fontsize=26)
    plt.tick_params(axis='x', which='major', labelsize=24)
    plt.tick_params(axis='y', which='major', labelsize=24)
    plt.ylabel('y, mm',fontsize=26)
    plt.title(text+name+' atm', fontsize=26)
    cbar.set_label('cm$^{-3}$', labelpad=-40, y=1.08, rotation=0)
    plt.savefig(path+text+name+' atm.png',dpi=500,bbox_inches='tight')
    plt.close()
    return()

def plot_dens_fx(R, text, name):
    hi, wi = np.shape(R)
    plt.imshow(R,extent=[0, wi * 1.2/1000,-int(hi/2)*1.2/1000,int(hi/2)*1.2/1000],cmap=used_colormap, vmin=0, vmax=5e19)
    cbar=plt.colorbar()
    plt.xlabel('z, mm',fontsize=26)
    plt.tick_params(axis='x', which='major', labelsize=24)
    plt.tick_params(axis='y', which='major', labelsize=24)
    plt.ylabel('y, mm',fontsize=26)
    plt.title(text+name+' atm', fontsize=26)
    cbar.set_label('cm$^{-3}$', labelpad=-40, y=1.08, rotation=0)
    plt.savefig(path+text+name+' atm_5e19.png',dpi=500,bbox_inches='tight')
    plt.close()
    return()


def MSU_routine(pathto, side, border, method, strt):

    A=PI.ReadIdeaFile(pathto)

    A=A-np.mean(A[50:150,100:600])
    A=-A
    
    A=A*(A>0)
    #A[:,650:]=0
    A=(cv2.blur(A,(10,10)))
    A=(cv2.blur(A,(10,10)))

    PredefinedAxis=600
    #=np.roll(A,int((np.amax(np.shape(A))/2)-PredefinedAxis),axis=0)
    #A=(cv2.blur(A,(10,10)))
    wi, hi = np.shape(A)   
    A_up_to_down=np.copy(A)
    A_up_to_down[int(wi/2):,:]=A_up_to_down[1:int(wi/2)+1,:][::-1]
    A_down_to_up=np.copy(A)
    A_down_to_up[1:int(wi/2)+1,:]=A_down_to_up[int(wi/2):,:][::-1]
    Amean=((A_up_to_down+A_down_to_up)/2)#*(A_down_to_up>0)*(A_up_to_down>0)) /2
    Amean[:,:strt]=0
    
    
    
    if side == 'Mean':
        np.savetxt(path + 'Mean Phase at '+ str(pathto[21:-4]) +' atm.txt', Amean)
        plot_phase(Amean[250:-250,0:350], 'Mean Phase at ', pathto[21:-4])
        result_mean,_,_,_=PI.calculus_abel_msu(Amean,600,border,1200,800,method,600,0)
        result_mean=cv2.blur(result_mean,(5,5))
        result_mean[:,:strt+5]=0
        diff=0
        np.savetxt(pathto+'Mean Density at '+str(pathto[21:-4])+' atm.txt', result_mean[250+diff:-(250+diff), strt+diff+5:strt+diff+355])
        plot_dens(result_mean[250+diff:-(250+diff), strt+diff+5:strt+diff+355], 'Mean Density at ', pathto[21:-4])
        plot_dens_fx(result_mean[250+diff:-(250+diff), strt+diff+5:strt+355+diff], 'Mean Density at ', pathto[21:-4])
        
    if side == 'Up':
        np.savetxt(path + 'Upper Phase at '+ str(pathto[21:-4]) +' atm.txt', A_up_to_down)
        plot_phase(A_up_to_down[250:-250,0:350], 'Upper Phase at ', pathto[21:-4])
        result_mean,_,_,_=PI.calculus_abel_msu(A_up_to_down,600,border,1200,800,method,600,0)
        result_mean=cv2.blur(result_mean,(5,5))
        result_mean[:,:strt+5]=0
        diff=0
        np.savetxt(pathto+'Upper Density at '+str(pathto[21:-4])+' atm.txt', result_mean[250+diff:-(250+diff), strt+diff+5:strt+diff+355])
        plot_dens(result_mean[250+diff:-(250+diff), strt+diff+5:strt+diff+355], 'Upper Density at ', pathto[21:-4])
        plot_dens_fx(result_mean[250+diff:-(250+diff), strt+diff+5:strt+355+diff], 'Upper Density at ', pathto[21:-4])
        
    if side == 'Down':
        np.savetxt(path + 'Lower Phase at '+ str(pathto[21:-4]) +' atm.txt', A_down_to_up)
        plot_phase(A_down_to_up[250:-250,0:350], 'Lower Phase at ', pathto[21:-4])
        result_mean,_,_,_=PI.calculus_abel_msu(A_down_to_up,600,border,1200,800,method,600,0)
        result_mean=cv2.blur(result_mean,(5,5))
        result_mean[:,:strt+5]=0
        diff=0
        np.savetxt(pathto+'Lower Density at '+str(pathto[21:-4])+' atm.txt', result_mean[250+diff:-(250+diff), strt+diff+5:strt+diff+355])
        plot_dens(result_mean[250+diff:-(250+diff), strt+diff+5:strt+diff+355], 'Lower Density at ', pathto[21:-4])
        plot_dens_fx(result_mean[250+diff:-(250+diff), strt+diff+5:strt+355+diff], 'Lower Density at ', pathto[21:-4])
         
    return()

path = 'K:\\Work\\4th_dat\\'
path1 = path+ 'res\\'
onlyfiles = [f for f in listdir(path1) if isfile(join(path1, f))]

for i in onlyfiles:
    pathto=path1+i
    method=1
    border='BORDER'
    side = 'Mean'
    MSU_routine(pathto, side, border, method, 0)    

        
