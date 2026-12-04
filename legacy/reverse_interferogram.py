# -*- coding: utf-8 -*-
"""
Created on Sun Jan 17 20:48:24 2021

@author: Юрий
"""


import abel
import numpy as np
from math import pi , cos, sqrt
import cv2
from PIL import ImageDraw, Image
import matplotlib.pyplot as plt

def phase_back(density, pixel_size):
    A=np.copy(density)
    phase_return=np.zeros_like(A)
    for i in range(0, np.shape(A)[0], 1):
        to_abel=A[512:,i]
        phase_raw=abel.hansenlaw.hansenlaw_transform(to_abel, direction='forward',dr=pixel_size,hold_order=0)
        phase_coeff=phase_raw/(1e14/(4.46*(808e-7)))
        phase_return[512:,i]=phase_coeff
        phase_return[1:513,i]=phase_coeff[::-1]
    return(phase_return)

import scipy

def angle_back(density,field11,pixel_size):
    ASim=np.copy(density)
    fieldSim=np.copy(field11)*1e6 #Gs
    onepix=pixel_size #cm
    summa=0
    phiSim=np.zeros_like(ASim)
    for ii in range(0,1024,1):
        print(ii)
        for i in range (512,1024,1): #512+RRR
            for r in range(i+1,1024,1):
                try:
                    summa=summa+fieldSim[r,ii]*ASim[r,ii]*((i-512)*onepix)*sqrt(1/(((r-512)*onepix)**2-((i-512)*onepix)**2))*onepix
                except:
                    pass
            phiSim[i,ii]=5.24*10**(-17)*((808*10**(-7))**2)*(summa)
            summa=0   
    phiSim[512:1024,:]=-phiSim[512:1024,:]
    phiSim[1:513,:]=phiSim[512:1024,:][::-1]
    phiSim=-phiSim
    return(phiSim)
    
import frequency_define as FD
def synt_int_creat(pathto,shot, ref_inter, phiSim, deltaSim, init_angle, shape, y_real_limit, z_real_limit, y_r_axis_limit, z_axis_limit, addname):
    #initialangle=-(pi/2 + int(init_angle)*(pi)/180)
    initialangle=int(init_angle)*(pi)/180
    AA=np.copy(phiSim)
    a,b=np.shape(phiSim)
    #AA[512:,:]=-AA[512:,:]
    AA[:512,:]=-AA[:512,:]
    gammaSim=((np.sin(AA+initialangle))) #not real gamma, real gamma=gamma1/gamma2
    gammanofieldSim=np.ones_like(gammaSim)*(np.sin(initialangle))

    real_freq=500#FD.frequency_def(ref_inter)  
    print(real_freq)
    
    NUx=0
    NUy=real_freq #пиков в сек      
    Bref=(np.ones_like(phiSim)*1e5)*gammanofieldSim
    Bprobe=(np.ones_like(phiSim)*1e5)*gammanofieldSim
    
    pixels_z=int((shape[0]/z_real_limit)*z_axis_limit)
    pixels_y=int((shape[1]/y_real_limit)*y_r_axis_limit)
    
    Breference_shaped_like_capacitor=np.zeros((pixels_y,pixels_z))
    Bfinal_shaped_like_capacitor=np.zeros((pixels_y,pixels_z))

    Breference=np.zeros_like(phiSim)
    for i in range(1,a,1):
        for j in range (1,b,1):
            ishifted=i-a/2
            jshifted=j
            Breference[i,j]=Bprobe[i,j]**2 + Bref[i,j]**2 + 2*Bprobe[i,j]*Bref[i,j]*cos(2*pi*(NUx*ishifted+0.0333*jshifted))
            
    Breference=cv2.resize(Breference, shape)
    
    if pixels_z<=shape[0] and pixels_y<=shape[1]:
        Breference_shaped_like_capacitor=Breference[int((shape[1]-pixels_y)/2):int((pixels_y+shape[1])/2),:pixels_z]
        
    if pixels_z>shape[0] and pixels_y>shape[1]:
        Breference_shaped_like_capacitor[int((pixels_y-shape[1])/2):int((pixels_y+shape[1])/2), :shape[0]]=Breference
    
    if pixels_z<=shape[0] and pixels_y>shape[1]:
        Breference_shaped_like_capacitor[int((pixels_y-shape[1])/2):int((pixels_y+shape[1])/2), :]=Breference[:,:pixels_z]
        
    if pixels_z>shape[0] and pixels_y<=shape[1]:
        Breference_shaped_like_capacitor[:, :shape[0]]=Breference[int((shape[1]-pixels_y)/2):int((pixels_y+shape[1])/2),:]
    
    Breference_shaped_like_capacitor=255*Breference_shaped_like_capacitor/np.amax(Breference_shaped_like_capacitor)
    BreferenceIm= Image.fromarray(Breference_shaped_like_capacitor)
    #BreferenceIm.save(pathto+shot+addname+'Ref_Field_from_int_Aga.tif')

    Bref=(np.ones_like(deltaSim)*1e5)*gammanofieldSim
    Bprobe=(np.ones_like(deltaSim)*1e5)*gammaSim
    gammacompare=Bprobe/Bref

    Bfinal=np.zeros_like(deltaSim)
    for i in range(1,a,1):
        for j in range (1,b,1):
            ishifted=i-a/2
            jshifted=j
            Bfinal[i,j]=Bprobe[i,j]**2 + Bref[i,j]**2 + 2*Bprobe[i,j]*Bref[i,j]*cos(2*pi*(NUx*ishifted+NUy*jshifted)-deltaSim[i,j]*2*pi)#+0.1*np.amax(Bprobe[i,j])
   
    #BfinalIm= Image.fromarray(Bfinal)
    #BfinalIm.save(pathto+shot+addname+'11.tif')


    Bfinal=cv2.resize(Bfinal, shape)  
    
    if pixels_z<=shape[0] and pixels_y<=shape[1]:
        Bfinal_shaped_like_capacitor=Bfinal[int((shape[1]-pixels_y)/2):int((pixels_y+shape[1])/2),:pixels_z]
        
    if pixels_z>shape[0] and pixels_y>shape[1]:
        Bfinal_shaped_like_capacitor[int((pixels_y-shape[1])/2):int((pixels_y+shape[1])/2), :shape[0]]=Bfinal
    
    if pixels_z<=shape[0] and pixels_y>shape[1]:
        Bfinal_shaped_like_capacitor[int((pixels_y-shape[1])/2):int((pixels_y+shape[1])/2), :]=Bfinal[:,:pixels_z]
        
    if pixels_z>shape[0] and pixels_y<=shape[1]:
        Bfinal_shaped_like_capacitor[:, :shape[0]]=Bfinal[int((shape[1]-pixels_y)/2):int((pixels_y+shape[1])/2),:]
    
    Bfinal_shaped_like_capacitor=255*Bfinal_shaped_like_capacitor/np.amax(Bfinal_shaped_like_capacitor)
    BfinalIm= Image.fromarray(Bfinal_shaped_like_capacitor)
    #BfinalIm.save(pathto+shot+addname+'.tif')
    cv2.imwrite(pathto+shot+addname+'.png', Bfinal_shaped_like_capacitor) 
    return(Bfinal)


