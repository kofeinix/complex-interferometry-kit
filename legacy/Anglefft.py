# -*- coding: utf-8 -*-
"""
Created on Fri Dec 21 20:56:05 2018

@author: Юрий
"""
import cv2
import pyfftw
import numpy as np
#import pycuda.autoinit
#import pycuda.gpuarray as gpuarray
#import skcuda.fft as cu_fft


def load_image(path):
    image = cv2.imread(path,0)
    return(image)
    
def Fou(image):
    f = pyfftw.empty_aligned(np.shape(image), dtype='complex128')
    f = pyfftw.interfaces.numpy_fft.fft2(image) 
    fshift = pyfftw.interfaces.numpy_fft.fftshift(f)
    return(fshift)

def Reverse(fshift,width,height,windowup,windowleft):
    polwidth=int(width/2) 
    polheight=int(height/2) 
    fshiftback=pyfftw.empty_aligned(np.shape(fshift), dtype='complex128')  
    fshiftback[polwidth-windowup:polwidth+windowup, polheight-windowleft:polheight+windowleft]=fshift[polwidth-windowup:polwidth+windowup, polheight-windowleft:polheight+windowleft]
    
    img_back = pyfftw.empty_aligned(np.shape(fshift), dtype='complex128')
    img_back = pyfftw.interfaces.numpy_fft.ifft2(pyfftw.interfaces.numpy_fft.ifftshift(fshiftback) ) 
    img_back = np.abs(img_back)  
    return(img_back)
    


    
def filterwindownp(image,a,b,border,filling):
    if filling==0:
        imagebordered=add_borders0(image,border)
    if filling==1:
        imagebordered=add_borders(image,border)
    if filling!=0 and filling!=1:
        print("ERROR") 
        
    fshift=Fou(imagebordered)
    Back=Reverse(fshift,np.shape(imagebordered)[0],np.shape(imagebordered)[1],a,b)
    image_back=Back[border:-border,border:-border]
    return(image_back)
     
    
def add_borders(image,borderlength):
    width,height=np.shape(image)
    addedimage=np.zeros((np.shape(image)[0]+2*borderlength,np.shape(image)[1]+2*borderlength))
    addedimage[borderlength:-borderlength,borderlength:-borderlength]=image[:,:]
    addedimage[borderlength:-borderlength,0:borderlength]=cv2.flip(image[:,0:borderlength],1)
    addedimage[borderlength:-borderlength,height+borderlength:height+2*borderlength]=cv2.flip(image[:,height-borderlength:height][::-1],1)
    
    addedimage[0:borderlength,:]=cv2.flip(addedimage[borderlength:2*borderlength,:][::-1],0)
    addedimage[width+borderlength:width+2*borderlength,:]=cv2.flip(addedimage[width:width+borderlength,:][::-1],0)
    return(addedimage)  
    
def add_borders0(image,borderlength):
    width,height=np.shape(image)
    addedimage=np.zeros((np.shape(image)[0]+2*borderlength,np.shape(image)[1]+2*borderlength))
    addedimage[borderlength:-borderlength,borderlength:-borderlength]=image[:,:]
    return(addedimage) 
        
 
def FouGPU(x):
    x_gpu = gpuarray.to_gpu(x)
    xf_gpu = gpuarray.empty((x.shape[0], x.shape[1]//2+1), np.complex128)
    plan_forward = cu_fft.Plan(x_gpu.shape, np.float64, np.complex128)
    cu_fft.fft(x_gpu, xf_gpu, plan_forward)
    return(xf_gpu.get(),x_gpu)
    
def inversefft_gpu(x,img_gpu):
    x_gpu=gpuarray.to_gpu(x)
    y_gpu = gpuarray.empty_like(img_gpu)
    plan_inverse = cu_fft.Plan(y_gpu.shape, np.complex128, np.float64)
    cu_fft.ifft(x_gpu, y_gpu, plan_inverse, True)
    return(y_gpu.get())
    
    
def filterwindowGPU(image,a,b,border,filling):
    if filling==0:
        imagebordered=add_borders0(image,border)
    if filling==1:
        imagebordered=add_borders(image,border)
    if filling!=0 and filling!=1:
        print("ERROR") 
        
    imagef,x_gpu=FouGPU(imagebordered)
    
    mask=np.zeros_like(imagef)
    mask[0:a,0:b]=1
    mask[imagef.shape[0]-a:imagef.shape[0],0:b]=1
    imagef=imagef*mask
    
    Back=inversefft_gpu(imagef,x_gpu)
    image_back=Back[border:-border,border:-border]
    return(image_back)
    
    
    