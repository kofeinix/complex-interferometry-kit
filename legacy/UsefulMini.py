# -*- coding: utf-8 -*-
"""
Created on Sun Dec  2 15:44:36 2018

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

from PIL import Image, ImageDraw
from scipy import signal
from skimage.measure import compare_ssim as ssim
from skimage.filters import (threshold_otsu, threshold_niblack,
                             threshold_sauvola)
import matplotlib
params = {'axes.labelsize': 28,

          'font.size': 22,

          'legend.fontsize': 22,

          'axes.titlesize': 20,

          'xtick.labelsize': 20,

          'ytick.labelsize': 20,

          'text.usetex': False,

          'figure.figsize': (16,11),

          'axes.unicode_minus': True}

matplotlib.rcParams.update(params)



def ReadIdeaFile(infilename):
    A = np.loadtxt(infilename, unpack=True)
    np.shape(A)
    return(A)

def show_new_image(imagee,rev):
    plt.figure(figsize=(15,15))
    if (rev==0):
        plt.imshow(imagee,cmap=My_Colormaps.my_dir)
        cbar=plt.colorbar()
        #plt.close()
    if (rev==1):
        plt.imshow(imagee,cmap=My_Colormaps.my_inv)
        cbar=plt.colorbar()
        #plt.close()
    if (rev!=1) and (rev!=0):
        raise TypeError('Unrecognized argument type %s to close' % type(rev))     
        
def save_image(image,path):
    plt.figure(figsize=(15,15))
    plt.imshow(image,cmap=My_Colormaps.my_inv)
    cbar=plt.colorbar()
    plt.savefig(path,dpi=300,bbox_inches='tight')
    
    
def linear_density(A):
    B=(A*1e14)/(4.46*808e-7)
    #show_new_image(B)
    return(B)
def density(A,R):
    for i in range(0,len(A),1):
        A[i]=A[i]*1e14/(4.46*(808e-7)*R)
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
    

def mse(x, y):
    return np.linalg.norm(x - y)

def invert(compare):
    compare=np.ones_like(compare)*255-compare
    return(compare)
def binary(image):
    output=np.zeros_like(image)
    output=255*(image>160)
    return(output)
def sau(image):
    thresh_sauvola = threshold_sauvola(image, window_size=201)
    binary_sauvola = 255*(image > thresh_sauvola)
    return(binary_sauvola)
def nib(image):
    thresh_niblack = threshold_niblack(image, window_size=201, k=0.90)
    binary_niblack = 255*(image > thresh_niblack)
    return(binary_niblack)

def comparatorForField(image, simulated):
    xmse=mse(image, simulated)
    xssim= ssim(image, simulated, data_range=255)
    cm = np.corrcoef(image.flat, simulated.flat)
    corrflat=cm[0, 1]
    coins = np.sum(image == simulated) / image.size
    corrmy=mycorr(image, simulated)
    return(xmse,xssim,corrflat,coins,corrmy)

def mycorr(image, simulated): 
    imageNORM=(image-np.amin(image))/(np.amax(image)-np.amin(image))
    simulatedNORM=(simulated-np.amin(simulated))/(np.amax(simulated)-np.amin(simulated))

    imageNORM_mean=imageNORM-np.mean(imageNORM)
    simulatedNORM_mean=simulatedNORM-np.mean(simulatedNORM)

    cm=signal.correlate(simulatedNORM_mean/(np.std(simulatedNORM)*len(simulatedNORM_mean.flatten())),imageNORM_mean/(np.std(imageNORM)),'same')
    np.amax(cm)
    return(np.amax(cm))

