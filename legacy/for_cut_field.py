# -*- coding: utf-8 -*-
"""
Created on Tue Apr 11 00:19:08 2023

@author: Юрий
"""

import MagneticFaraday as MF
import ABEL1 as A1
import UsefulMini as um
import os, shutil 
from os import listdir
from os.path import isfile, join
from subprocess import Popen
import subprocess
import numpy as np
import scipy 
import cv2
import matplotlib.pyplot as plt
import matplotlib.axes as ax
import matplotlib.cm as cm 
from matplotlib import colors
from matplotlib.ticker import LogFormatter 
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
import math
import reverse_interferogram as RI
from math import pi
from numba import jit, njit, prange
from skimage import io
import Post_IDEA as PI

def set_size(w,h, ax=None):
    """ w, h: width, height in inches """
    if not ax: ax=plt.gca()
    l = ax.figure.subplotpars.left
    r = ax.figure.subplotpars.right
    t = ax.figure.subplotpars.top
    b = ax.figure.subplotpars.bottom
    figw = float(w)/(r-l)
    figh = float(h)/(t-b)
    ax.figure.set_size_inches(figw, figh)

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
    print(np.mean(imageref[0:100,200:300])/np.mean(image[0:100,200:300]))
    image=image*(np.mean(imageref[0:100,200:300])/np.mean(image[0:100,200:300]))

    return(image,imageref)


onepix = 2.6e-6

cm1 = LinearSegmentedColormap.from_list("MyCmapName",[(141/255,29/255,126/255), (1/255,124/255,189/255),(0/255,168/255,120/255), (255/255,238/255,112/255),(252/255,129/255,0/255)],  N=50)
cm2 = LinearSegmentedColormap.from_list("MyCmapName",[(128/255,0/255,128/255),(0/255,0/255,205/255), (135/255,203/255,235/255), (1,1,1),(0/255,168/255,120/255), (255/255,238/255,112/255),(252/255,129/255,0/255)],  N=50)
cm3= LinearSegmentedColormap.from_list("MyCmapName",[(128/255,0/255,128/255),(0/255,0/255,205/255), (135/255,203/255,235/255),(0/255,168/255,120/255), (255/255,238/255,112/255),(252/255,129/255,0/255)],  N=50)

#cm1 = LinearSegmentedColormap.from_list("MyCmapName",['lightblue','b','red','darkred'],  N=50)
cm1_listed=cm1(np.linspace(0, 1, 256))
cm1_listed[:1, :] = np.array([1, 1, 1, 1])
newcm1 = ListedColormap(cm1_listed)
    
cm3_listed=cm3(np.linspace(0, 1, 256))
cm3_listed[:1, :] = np.array([1, 1, 1, 1])
newcm3 = ListedColormap(cm3_listed)

######### TABLE OF SHOTS  ##############
###### shot_number, delay, energy, z_axis_limit, angles_x3, year ######

TABLE_SHOTS =np.array([
 [52992, -100, 452, 2000, '-2', '-2', '-2', 2018],
 [53075, 188, 489, 2070, '-2', '-2', '-2', 2018],
 [53073, -89, 461, 1235, '-2', '-2', '-2', 2018],
 [53084, -396, 471, 1030, '-2', '-2', '-2', 2018],
 [53088, -16, 471, 2020, '-2', '-2', '-2', 2018],
 [53115, -355, 458, 1470, '-2', '-2', '-2', 2018],
 [53116, -296, 216, 1680, '-2', '-2', '-2', 2018],
 [53136, -227, 221, 1570, '-2', '-2', '-2', 2018],
 [52991, 19, 464, 3751, '-2', '-2', '-2', 2018],
 [52992, -100, 452, 3751, '-2', '-2', '-2', 2018],
 [53105, -354, 231, 990, '-2', '-2', '-2', 2018],
 [54635, 164, 548, 3000, '2', '2', '2', 2019],
 [54640, -96, 550, 3000, '2', '2', '2', 2019],
 [54657, -610, 539, 1400,'2', '2', '2', 2019],
 [54662, -146, 525, 1400,'3', '30', '3',2019],
 [54663, -459, 512, 1400, '3', '+30', '3', 2019],
 [54664, -395, 535, 1400, '3', '3', '3', 2019],
 [54674, -473, 464, 1000, '3', '-3', '2', 2019],
 [53016, -54, 490, 1500,  '-2', '-2', '-2', 2018],
 [58634, 7, 635, 1500, '2', '2', '2', 2022],
 [58635, -198, 618, 2000 ,'2', '2', '2', 2022],
 [58639, -155, 621, 1000 ,'2', '2', '2', 2022],
 [58640, -99, 587, 2000, '2', '2', '2', 2022],
 [57708, 298, 546, 2000, '2', '2', '2', 2021],
 ])
path_to_all_folders=pathto='K:\\Work\\PALS\\Vlachos_experimental_images\\SPC_0p25radius\\process\\'

shot_number='57708'
frame_number='3'
Angle_switch='define' #'pre-defined' or 'define' 
Angle_value_switch='pos' # pos or neg
After_abel_switch='pos' # pos or neg
Log_switch='Lin' # Log or Lin  #WARNING LOG ONLY IF POSITIVE ABEL
if Log_switch=='Log':
    used_colormap=newcm1
else:
    used_colormap=cm.seismic
Phase_is_present='Yes'
part='Low' #Up or Low

table_shot_number=np.where(TABLE_SHOTS==shot_number)[0][0]
pathto=path_to_all_folders+(shot_number)+'_1e18\\'+(frame_number)+'\\'
shot=(shot_number)+'_'+(frame_number)
image,imageref = GetPolarImages(pathto,shot)

if int(TABLE_SHOTS[table_shot_number,7])==2018:
    d12=430
    d23=385
if int(TABLE_SHOTS[table_shot_number,7])==2019:
    d12=280   #ps #2019
    d23=430  #ps  #2019
if (int(TABLE_SHOTS[table_shot_number,7])==2022 or int(TABLE_SHOTS[table_shot_number,7])==2021):
    d12=300   #ps #2019
    d23=300  #ps  #2019

Shift=0
axis=512

initial_delay=TABLE_SHOTS[table_shot_number,1]
if frame_number=='1':
    delay=int(initial_delay)
    init_angle=TABLE_SHOTS[table_shot_number,4]

if frame_number=='2':
    delay=int(initial_delay)+d12
    init_angle=TABLE_SHOTS[table_shot_number,5]
if frame_number=='3':
    delay=int(initial_delay)+d12+d23
    init_angle=TABLE_SHOTS[table_shot_number,6]
    
Energy=int(TABLE_SHOTS[table_shot_number,2])
z_axis_limit = int(TABLE_SHOTS[table_shot_number,3])
y_r_axis_limit = 1500

try:
    os.mkdir(pathto+'Tomasz_Current\\')
except:
    print('already exist')



gamma1=MF.find_gamma(image,imageref,100,40)

#initialangle=-(pi/2 + int(init_angle)*(pi)/180)
initialangle=pi/2+int(init_angle)*(pi)/180
#angle=(-np.arccos(gamma1*np.cos(initialangle))-initialangle)
angle=+np.arccos(gamma1*np.cos(initialangle))-initialangle
angle1,coeffy,coeffz=A1.stretch_1024(angle)

#DEFINE SHIFT HERE 
SHIFTING = 0
angle1 = np.roll(angle1,SHIFTING, axis=0)
angle1[1:513,:]=angle1[512:,:][::-1]
#angle1[1:513,:]=angle1[512:,:][::-1]
#angle1[512:,:]=-angle1[512:,:]
if Angle_value_switch=='pos':
    angle1=angle1*(angle1>0)
for i in range(0,np.shape(angle1)[0],1):
    for j in range(0,np.shape(angle1)[1],1):
        if math.isfinite(angle1[i,j])==False:   
            angle1[i,j]=0
      
        
A=np.loadtxt(pathto+shot+'_Phase.txt')
N, M = np.shape(A)

_,xx,yy,zz=A1.readfile(pathto,'xxyy.dat', error=False, t_shape=np.shape(angle))
xx = xx/np.amax(xx)
yy = yy/np.amax(yy)
yy = 1e6 * yy * (N * onepix)/2
xx = 1e6 *xx * M * onepix 



A,y_coeff,x_coeff=A1.stretch_1024(A)
py = onepix / y_coeff
px = onepix / x_coeff

A=np.fliplr(A)

A=np.roll(A,SHIFTING,axis=0)
um.save_image(A,pathto+'PhaseNoSym.png')
um.show_new_image(A,1)

#DEFINE AREA 
A=A-np.mean(A[0:100,400:800])
if np.mean(A[412:612,0:200])<-1:
    A=-A

A=A*(A>0)
A=(cv2.blur(A,(10,10)))
A=(cv2.blur(A,(10,10)))


PredefinedAxis=512

#A[PredefinedAxis-min(PredefinedAxis,np.shape(A)[0]-PredefinedAxis):PredefinedAxis]=A[PredefinedAxis:PredefinedAxis+min(PredefinedAxis,np.shape(A)[0]-PredefinedAxis)][::-1]
A[PredefinedAxis:PredefinedAxis+min(PredefinedAxis,np.shape(A)[0]-PredefinedAxis)]=A[PredefinedAxis-min(PredefinedAxis,np.shape(A)[0]-PredefinedAxis):PredefinedAxis][::-1]
um.show_new_image(A,1)
if A[511,100]==A[512,100]:
    for i in range(0,1024,1):
        A[:,i]=scipy.ndimage.interpolation.shift(A[:,i], 0.5, order=3)


#A=np.roll(A,10,axis=0)


width,height=np.shape(A)


B=np.copy(A)

um.save_image(B,pathto+'PhaseMirrAF1.png')
np.savetxt(pathto+'PhaseMirrAF1.dat', B)

N,M=np.shape(B)

result0,resultphase,resultrad,resultshape=PI.calculus_abel_vlac(A,512,'ABSOLUTE',N,M,2,700,20, py*1e6)

result0=result0*(result0>0)
resultphase=resultphase*(resultphase>0)
resultphase=cv2.blur(resultphase,(9,9))
result0=cv2.blur(result0,(9,9))

result0[513:1024,:]=result0[1:512,:][::-1]
resultphase[513:1024,:]=resultphase[1:512,:][::-1]

um.show_new_image(resultrad,1)
um.show_new_image(resultshape,1)
um.show_new_image(B,1)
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

um.save_image(resultphase,pathto+'resultphase.png')
um.save_image(result0,pathto+'result0.png')
np.savetxt(pathto+'resultphase.dat', resultphase)
np.savetxt(pathto+'result0.dat', result0)

result01=result0
density = result0
resultshape=result01>1e18
resultradcont=A1.findrad_outofshape(resultshape)
Shift=0

N=1024
axis=512
S1,Sleft,Sleft1,Sright,Sright1,Snorm=MF.findSknownaxis_virt(np.roll(angle1,Shift,axis=0),1024,-1,axis,resultradcont,processing_dim=1024, ignoreborder=True, FuncShift=result01, shift='exponential')        #exponential, Gauss_Shift, No_Shift, Uniform_Shift or Phase_Shift, line_through_zero
Sright=-Sright
Sright1=-Sright1


if part=='Low':
    Spart=np.copy(Sright)
    Spart1=np.copy(Sright1)

if part=='Up':
    Spart=np.copy(Sleft)
    Spart1=np.copy(Sleft1)
A1.save(xx,yy,zz, Spart, pathto, shot+'_Angle_Modified.dat')
A1.save(xx,yy,zz, Spart1, pathto, shot+'_Angle_Normalized.dat')

props = dict(boxstyle='round', facecolor='white', alpha=1)

f = plt.figure()
if Log_switch=='Lin':
    angle_max=0.03
    angle_min=-0.03
    norm = None
if Log_switch=='Log':
    norm = colors.LogNorm(0.0001, )
    angle_max=None
    angle_min=None 
    tick_max=np.floor(np.amax(angle1)*100)/100
    if tick_max==1e-4 or tick_max==3e-4 or tick_max==1e-3  or tick_max==3e-3 or tick_max==1e-2  or tick_max==3e-2:
        tick_max=1e5*tick_max
ax=f.add_subplot(111)
plt.imshow(((cv2.blur(angle1,(1,1)))),extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=used_colormap, vmax=angle_max, vmin=angle_min, norm=norm)
cbar=plt.colorbar()
if Log_switch=='Log':
    cbar.set_ticks([1e-4,3e-4, 1e-3, 3e-3, 1e-2, 3e-2, tick_max ])
    cbar.set_ticklabels(['1e-4', '3e-4', "1e-3", '3e-3 ',"1e-2", "3e-2", str(tick_max)])
cbar.ax.tick_params(labelsize=22)
plt.title('Original angle', fontsize=22,  y=1.01)
cbar.set_label(r'$\varphi$ [rad]', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
plt.xlabel('z [$\mu$m]')
plt.ylabel('y [$\mu$m]')
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
    ax.spines[side].set_linewidth(2)
plt.xticks(np.arange(min(xx), max(xx)+1, 500))
plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 250))
axes = plt.gca()
axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
axes.set_xlim([0,z_axis_limit])
plt.text(0.94,0.02,shot +'\n'+r'$\varphi_0$='+str(init_angle)+'$^o$\n'+'t=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
plt.savefig(pathto+shot+'_OriginalAngle.jpg',dpi=500,bbox_inches='tight')
plt.close()

f = plt.figure()
if Log_switch=='Lin':
    angle_max=0.03
    angle_min=-0.03
    norm = None
if Log_switch=='Log':
    norm = colors.LogNorm(0.0001,)
    tick_max=np.floor(np.amax(Spart)*100)/100
    if tick_max==1e-4 or tick_max==3e-4 or tick_max==1e-3  or tick_max==3e-3 or tick_max==1e-2  or tick_max==3e-2:
        tick_max=1e5*tick_max
    angle_max=None
    angle_min=None 
ax=f.add_subplot(111)
plt.imshow(((cv2.blur(Spart,(1,1)))),extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=used_colormap, vmax=angle_max, vmin=angle_min, norm=norm)
cbar=plt.colorbar()
if Log_switch=='Log':
    cbar.set_ticks([1e-4,3e-4, 1e-3, 3e-3, 1e-2, 3e-2, tick_max])
    cbar.set_ticklabels(['1e-4', '3e-4', "1e-3", '3e-3 ',"1e-2", "3e-2", str(tick_max)])
cbar.ax.tick_params(labelsize=22)
plt.title('Modified angle', fontsize=22, y=1.01)
cbar.set_label(r'$\varphi$ [rad]', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
plt.xlabel('z [$\mu$m]')
plt.ylabel('y [$\mu$m]')
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
    ax.spines[side].set_linewidth(2)
plt.xticks(np.arange(min(xx), max(xx)+1, 500))
plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 250))
axes = plt.gca()
axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
axes.set_xlim([0,z_axis_limit])
plt.text(0.94,0.02,shot +'\n'+r'$\varphi_0$='+str(init_angle)+'$^o$\n'+'t=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
plt.savefig(pathto+shot+'_ModAngle.jpg',dpi=500,bbox_inches='tight')
plt.close()

angle_or=np.copy(angle1)
Spart_or=np.copy(Spart)
#angle1[:,1000:]=0
#Spart[:,1000:]=0
#Spart1[:,1000:]=0

#angle1[:,:150]=0
#Spart[:,:150]=0
#Spart1[:,:150]=0



f = plt.figure()
if Log_switch=='Lin':
    angle_max=0.03
    angle_min=-0.03
    norm = None
if Log_switch=='Log':
    norm = colors.LogNorm(0.0001, )
    tick_max=np.floor(np.amax(angle1)*100)/100
    if tick_max==1e-4 or tick_max==3e-4 or tick_max==1e-3  or tick_max==3e-3 or tick_max==1e-2  or tick_max==3e-2:
        tick_max=1e5*tick_max
    angle_max=None
    angle_min=None 
ax=f.add_subplot(111)
plt.imshow(((cv2.blur(angle1*resultshape,(1,1)))),extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=used_colormap, vmax=angle_max, vmin=angle_min, norm=norm)
cbar=plt.colorbar()
if Log_switch=='Log':
    cbar.set_ticks([1e-4,3e-4, 1e-3, 3e-3, 1e-2, 3e-2, tick_max])
    cbar.set_ticklabels(['1e-4', '3e-4', "1e-3", '3e-3 ',"1e-2", "3e-2", str(tick_max)])
cbar.ax.tick_params(labelsize=22)
plt.title('Original angle cut', fontsize=22, y=1.01 )
cbar.set_label(r'$\varphi$ [rad]', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
plt.xlabel('z [$\mu$m]')
plt.ylabel('y [$\mu$m]')
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
    ax.spines[side].set_linewidth(2)
plt.xticks(np.arange(min(xx), max(xx)+1, 500))
plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 250))
axes = plt.gca()
axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
axes.set_xlim([0,z_axis_limit])
plt.text(0.94,0.02,shot +'\n'+r'$\varphi_0$='+str(init_angle)+'$^o$\n'+'t=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
plt.savefig(pathto+shot+'_OriginalAngle_cut.jpg',dpi=500,bbox_inches='tight')
plt.close()

f = plt.figure()
if Log_switch=='Lin':
    angle_max=0.036
    angle_min=0
    norm = None
if Log_switch=='Log':
    norm = colors.LogNorm(0.0001,)
    tick_max=np.floor(np.amax(angle1)*100)/100
    if tick_max==1e-4 or tick_max==3e-4 or tick_max==1e-3  or tick_max==3e-3 or tick_max==1e-2  or tick_max==3e-2:
        tick_max=1e5*tick_max
    angle_max=None
    angle_min=None 
ax=f.add_subplot(111)
plt.imshow(((cv2.blur(Spart*resultshape,(1,1)))),extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=used_colormap, vmax=angle_max, vmin=angle_min, norm=norm)
cbar=plt.colorbar()
if Log_switch=='Log':
    cbar.set_ticks([1e-4,3e-4, 1e-3, 3e-3, 1e-2, 3e-2, tick_max])
    cbar.set_ticklabels(['1e-4', '3e-4', "1e-3", '3e-3 ',"1e-2", "3e-2", str(tick_max)])
cbar.ax.tick_params(labelsize=22)
plt.title('Modified angle cut', fontsize=22, y=1.01 )
cbar.set_label(r'$\varphi$ [rad]', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
plt.xlabel('z [$\mu$m]')
plt.ylabel('y [$\mu$m]')
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
    ax.spines[side].set_linewidth(2)
plt.xticks(np.arange(min(xx), max(xx)+1, 500))
plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 250))
axes = plt.gca()
axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
axes.set_xlim([0,z_axis_limit])
plt.text(0.94,0.02,shot +'\n'+r'$\varphi_0$='+str(init_angle)+'$^o$\n'+'t=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
plt.savefig(pathto+shot+'_ModAngle_cut_lin.jpg',dpi=500,bbox_inches='tight')
plt.close()


    
f = plt.figure()
if Log_switch=='Lin':
    dens_max=3e19
    dens_min=1e18
    norm = None
if Log_switch=='Log':
    norm = colors.LogNorm(1e18, )
    max_order=len(str(int(np.amax(density))))-1
    tick_max=((np.floor(np.amax(density)/10**(max_order)))*10**(max_order))
    if tick_max==1e18 or tick_max==3e18 or tick_max==1e19  or tick_max==3e19:
        tick_max=1e5*tick_max
    dens_max=None
    dens_min=None 
ax=f.add_subplot(111)
plt.imshow(density,extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=newcm1, norm=norm, vmax=dens_max, vmin=dens_min)
cbar = plt.colorbar()
if Log_switch=='Log':
    cbar.set_ticks([1e18, 3e18, 1e19, 3e19, tick_max])
    cbar.set_ticklabels(["1e18", "3e18", "1e19", "3e19", str(tick_max).replace('e+', 'e')])
cbar.ax.tick_params(labelsize=22, which='minor', width=2, length=5)
cbar.ax.tick_params(labelsize=22, which='major', width=2, length=5)
plt.title('Plasma density', fontsize=22, y=1.01 )
cbar.set_label(r'$n_e [cm^{-3}]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
plt.xlabel('z [$\mu$m]')
plt.ylabel('y [$\mu$m]')
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
    ax.spines[side].set_linewidth(2)
plt.xticks(np.arange(min(xx), max(xx)+1, 500))
plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 250))
axes = plt.gca()
axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
axes.set_xlim([0,z_axis_limit])
plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
plt.savefig(pathto+shot+'_Density.jpg',dpi=500,bbox_inches='tight')
plt.close()



try:
    if Log_switch=='Lin':
        phase_max=15
        phase_min=0
        norm = None
    if Log_switch=='Log':
        norm = colors.LogNorm(0.01, )
        tick_max=int(np.floor(np.amax(phase)))
        if tick_max==0.01 or tick_max==0.1 or tick_max==1  or tick_max==10 or tick_max==15:
            tick_max=1e5*tick_max
        phase_max=None
        phase_min=None 
    f = plt.figure()
    ax=f.add_subplot(111)
    plt.imshow(((cv2.blur(phase,(1,1)))),extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=newcm1, vmax=phase_max, vmin=phase_min, norm=norm)
    cbar = plt.colorbar()
    if Log_switch=='Log':
        cbar.set_ticks([0.01, 0.1, 1, 10, 15, tick_max])
        cbar.set_ticklabels(["0.01", "0.1", "1", "10",'15', str(tick_max)])
    cbar.ax.tick_params(labelsize=22, which='minor', width=2, length=5)
    cbar.ax.tick_params(labelsize=22, which='major', width=2, length=5)
    plt.title('Phase', fontsize=22, y=1.01 )
    cbar.set_label(r'$rad/2\pi$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
    plt.xlabel('z [$\mu$m]')
    plt.ylabel('y [$\mu$m]')
    plt.tick_params(axis='both', which='major', labelsize=20)
    plt.tick_params(axis='both', which='minor', labelsize=20)
    for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
        ax.spines[side].set_linewidth(2)
        plt.xticks(np.arange(min(xx), max(xx)+1, 500))
    plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 250))
    axes = plt.gca()
    axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
    axes.set_xlim([0,z_axis_limit])
    plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
    plt.savefig(pathto+shot+'_Phase.jpg',dpi=500,bbox_inches='tight')
    plt.close()
except:
    pass




result000,result000_like_dens=PI.calculus_abel_magnetic1(cv2.blur(Sleft1,(1,1)),1024,1024,2,1024,0,resultradcont,py*1e6, ignoreborder=False )
result000_like_dens=cv2.blur(result000_like_dens,(10,10))
field2=MF.calculate_field_virt(result000_like_dens,result01,resultradcont, ignoreborder=True)
field11=field2*resultshape

leftright_len=1024 #-> np.amax(xx)
updown_len=1024
updown_delta=int((1024-updown_len)/2)

#field11[:,700:]=0

f = plt.figure()
ax=f.add_subplot(111)
if Log_switch=='Log':
    norm = colors.LogNorm(0.01, )
    max_order=len(str(int(np.amax(field11))))-1
    tick_max=int((np.floor(np.amax(field11)/10**(max_order)))*10**(max_order))
    if tick_max==0.01 or tick_max==0.03 or tick_max==0.1  or tick_max==0.3 or tick_max==1 or tick_max==3:
        tick_max=1e5*tick_max
    field11=field11*(field11>0)
    field_max=20
    field_min=None    
if Log_switch=='Lin':
    norm=None
    field_max=8
    field_min=0
plt.imshow((field11)[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=newcm1, vmax=field_max, vmin=field_min, norm=norm)
cbar = plt.colorbar()
if Log_switch=='Log':
    cbar.set_ticks([0.01, 0.03, 0.1, 0.3,  1, 3, tick_max])
    cbar.set_ticklabels(["0.01",'0.03', '0.1','0.3', '1', "3", str(tick_max)])
cbar.ax.tick_params(labelsize=22, which='minor', width=2, length=5)
cbar.ax.tick_params(labelsize=22, which='major', width=2, length=5)
cbar.set_label(r'$B_{\varphi}$ [MG]', labelpad=-55, y=1.06, rotation=0, fontweight='bold')
plt.xlabel('z [$\mu$m]')
plt.ylabel('r [$\mu$m]')
plt.title('B field', fontsize=22, y=1.01 )
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
    ax.spines[side].set_linewidth(2)
plt.xticks(np.arange(min(xx), max(xx)+1, 250))
plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 200))
axes = plt.gca()
axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
axes.set_xlim([0,z_axis_limit])
plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
plt.savefig(pathto+shot+'_Field_noncorr_log.png',dpi=500,bbox_inches='tight')
plt.close()

A1.save(xx,yy,zz, field11, pathto, shot+'_Field.dat')

circz,circrad,fullcurr=MF.curDens_virt(-field11,resultradcont, pixel_size_r=abs(yy[1]-yy[1025])*1e-6, pixel_size_z=abs(xx[1]-xx[2])*1e-6 ) #minus because B_phi is negative
#  this was current! Meaning the positive charge direction
#  multiply by -1 to take the ELECTRONS MOVING
circz=-circz
circrad=-circrad


'''
resultshape_smaller=result01>2e18
circz = circz*resultshape_smaller
circrad = circrad*resultshape_smaller
fullcurr = fullcurr*resultshape_smaller
'''

totcurdir_z,totcurinv_z=MF.integrate_current(circz, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=False)
totcurdir_r,totcurinv_r=MF.integrate_current_R(circrad, pixel_size_r=abs(yy[1]-yy[1025])*1e-6, pixel_size_z=abs(xx[1]-xx[2])*1e-6,diameter=False)


f = plt.figure() 
if Log_switch=='Log':
    norm = colors.LogNorm(1e9, )
    max_order=len(str(int(np.amax(circz))))-1
    tick_max=(np.floor(np.amax(circz)/10**(max_order)))*10**(max_order)
    if tick_max==1e9 or tick_max==1e10 or tick_max==1e11  or tick_max==1e12 or tick_max==1e13:
        tick_max=1e5*tick_max
    curr_max=None
    curr_min=None    
if Log_switch=='Lin':
    norm=None
    curr_max=1e13
    curr_min=0
ax=f.add_subplot(111)
plt.imshow(((cv2.blur(circz*(circz>0),(1,1))))[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=newcm1, norm=norm, vmax=curr_max, vmin=curr_min)
cbar=plt.colorbar()
cbar.ax.tick_params(labelsize=22)
cbar.set_label(r'j$_{z}$ [A/m$^2]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
plt.xlabel('z [$\mu$m]')
plt.ylabel('r [$\mu$m]')
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
if Log_switch=='Log':
    cbar.set_ticks([1e9, 1e10, 1e11, 1e12, 1e13, tick_max])
    cbar.set_ticklabels(["1e9",'1e10', '1e11','1e10', '1e13', "{:.0e}".format(tick_max).replace('e+', 'e')])
for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
    ax.spines[side].set_linewidth(2)
plt.xticks(np.arange(min(xx), max(xx)+1, 250))
plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 200))
plt.title('Direct current density Z', fontsize=22, y=1.08, pad=14 )
axes = plt.gca()
axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
axes.set_xlim([0,z_axis_limit])
plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
plt.savefig(pathto+shot+'_CurrDens_Z_Direct_log.jpg',dpi=500,bbox_inches='tight')
bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
width, height = bbox.width, bbox.height
plt.close()




f = plt.figure() 
if Log_switch=='Log':
    norm = colors.LogNorm(1e9, )
    max_order=len(str(int(-np.amin(circz))))-1
    tick_max=(np.floor(-np.amin(circz)/10**(max_order)))*10**(max_order)
    if tick_max==1e9 or tick_max==1e10 or tick_max==1e11  or tick_max==1e12 or tick_max==1e13:
        tick_max=1e5*tick_max
    curr_max=None
    curr_min=None    
if Log_switch=='Lin':
    norm=None
    curr_max=1e13
    curr_min=0
ax=f.add_subplot(111)
plt.imshow((-1*(cv2.blur(circz*(circz<0),(1,1))))[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=newcm1, norm=norm, vmax=curr_max, vmin=curr_min)
cbar=plt.colorbar()
cbar.ax.tick_params(labelsize=22)
cbar.set_label(r'j$_{z}$ [A/m$^2]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
plt.xlabel('z [$\mu$m]')
plt.ylabel('r [$\mu$m]')
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
    ax.spines[side].set_linewidth(2)
if Log_switch=='Log':
    cbar.set_ticks([1e9, 1e10, 1e11, 1e12, 1e13, tick_max])
    cbar.set_ticklabels(["1e9",'1e10', '1e11','1e12', '1e13', "{:.0e}".format(tick_max).replace('e+', 'e')])
plt.xticks(np.arange(min(xx), max(xx)+1, 500))
plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 250))
plt.title('Return current density Z', fontsize=22, y=1.08, pad=14)
axes = plt.gca()
axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
axes.set_xlim([0,z_axis_limit])
plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
plt.savefig(pathto+shot+'_CurrDens_Z_Return_log.jpg',dpi=500,bbox_inches='tight')
bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
width, height = bbox.width, bbox.height
plt.close()

f = plt.figure()
if Log_switch=='Log':
    norm = colors.LogNorm(1e9, )
    max_order=len(str(int(np.amax(circrad))))-1
    tick_max=(np.floor(np.amax(circrad)/10**(max_order)))*10**(max_order)
    if tick_max==1e9 or tick_max==1e10 or tick_max==1e11  or tick_max==1e12 or tick_max==1e13:
        tick_max=1e5*tick_max
    curr_max=None
    curr_min=None    
if Log_switch=='Lin':
    norm=None
    curr_max=1e13
    curr_min=0
ax=f.add_subplot(111)
plt.imshow(((cv2.blur(circrad*(circrad>0),(1,1))))[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=newcm1, norm=norm, vmax=curr_max, vmin=curr_min)
cbar=plt.colorbar()
cbar.ax.tick_params(labelsize=22)
cbar.set_label(r'j$_{r}$ [A/m$^2]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
plt.xlabel('z [$\mu$m]')
plt.ylabel('r [$\mu$m]')
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
    ax.spines[side].set_linewidth(2)
if Log_switch=='Log':
    cbar.set_ticks([1e9, 1e10, 1e11, 1e12, 1e13, tick_max])
    cbar.set_ticklabels(["1e9",'1e10', '1e11','1e12', '1e13', "{:.0e}".format(tick_max).replace('e+', 'e')])
plt.xticks(np.arange(min(xx), max(xx)+1, 500))
plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 250))
plt.title('Away current density R', fontsize=22, y=1.08, pad=14)
axes = plt.gca()
axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
axes.set_xlim([0,z_axis_limit])
plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
plt.savefig(pathto+shot+'_CurrDens_R_Away_log.jpg',dpi=500,bbox_inches='tight')
bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
width, height = bbox.width, bbox.height
plt.close()

f = plt.figure()
if Log_switch=='Log':
    norm = colors.LogNorm(1e9, )
    max_order=len(str(int(-np.amin(circrad))))-1
    tick_max=(np.floor(-np.amin(circrad)/10**(max_order)))*10**(max_order)
    if tick_max==1e9 or tick_max==1e10 or tick_max==1e11  or tick_max==1e12 or tick_max==1e13:
        tick_max=1e5*tick_max
    curr_max=None
    curr_min=None    
if Log_switch=='Lin':
    norm=None
    curr_max=1e13
    curr_min=0
ax=f.add_subplot(111)
plt.imshow((-1*(cv2.blur(circrad*(circrad<0),(1,1))))[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=newcm1, norm=norm, vmax=curr_max, vmin=curr_min)
cbar=plt.colorbar()
cbar.ax.tick_params(labelsize=22)
cbar.set_label(r'j$_{r}$ [A/m$^2]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
plt.xlabel('z [$\mu$m]')
plt.ylabel('r [$\mu$m]')
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
    ax.spines[side].set_linewidth(2)
if Log_switch=='Log':
    cbar.set_ticks([1e9, 1e10, 1e11, 1e12, 1e13, tick_max])
    cbar.set_ticklabels(["1e9",'1e10', '1e11','1e12', '1e13', "{:.0e}".format(tick_max).replace('e+', 'e')])
plt.xticks(np.arange(min(xx), max(xx)+1, 500))
plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 250))
plt.title('Return current density R', fontsize=22, y=1.08, pad=14 )
axes = plt.gca()
axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
axes.set_xlim([0,z_axis_limit])
plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
plt.savefig(pathto+shot+'_CurrDens_R_Return_log.jpg',dpi=500,bbox_inches='tight')
bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
width, height = bbox.width, bbox.height
plt.close()

A1.save(xx,yy,zz, circz, pathto, shot+'_CurrDens_Z.dat')
A1.save(xx,yy,zz, circrad, pathto, shot+'_CurrDens_R.dat')


try:
    os.mkdir(pathto+'Z_current\\')
except:
    print('Z current folder already exist')
f = plt.figure()
ax=f.add_subplot(111)
plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]), np.arange(leftright_len)*abs(xx[1]-xx[2])*0, color='darkgrey')
plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z[:leftright_len]/1e6,color='black',label='dir',linewidth=2) 
plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z[:leftright_len]/1e6,'firebrick',label='ret',linewidth=2)
plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z[:leftright_len]/1e6+totcurinv_z[:leftright_len]/1e6,'green',label='diff',linewidth=2)
fig = plt.gcf()
plt.title('Currents Z')
plt.xlabel('z [$\mu$m]')
plt.ylim(top=1.2, bottom=-1.2)
plt.xlim(left=0, right=z_axis_limit)
plt.ylabel('I$_{z}$[MA]', fontweight='bold')
plt.text(1.1,0.1,shot + "\nt=" + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=25, fontweight='bold',bbox=props, horizontalalignment='left', verticalalignment='bottom', transform = ax.transAxes)
leg=plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
leg_lines = leg.get_lines()
plt.setp(leg_lines, linewidth=3)
plt.setp(leg.get_texts(), fontsize='small')
set_size(width, height)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
    ax.spines[side].set_linewidth(2)
plt.xticks(np.arange(min(xx),z_axis_limit+1, 500))
plt.savefig(pathto+'Z_current\\'+shot+'_Currents_Z.jpg',dpi=500,bbox_inches='tight')
plt.close()

try:
    os.mkdir(pathto+'R_current\\')
except:
    print('R current folder already exist')

f = plt.figure()
yyy_coord_lim=512
yyy_mkm_lim=max(yy)
yyy_mkm_lim_new=y_r_axis_limit
yyy_coord_lim_new=int((yyy_coord_lim/yyy_mkm_lim)*yyy_mkm_lim_new)
if yyy_coord_lim_new>yyy_coord_lim:
    yyy_coord_lim_new=yyy_coord_lim
    
ax=f.add_subplot(111)
plt.plot(np.arange(yyy_coord_lim_new)*abs(yy[1]-yy[1025]),totcurdir_r[:yyy_coord_lim_new]/1e6,color='blue',label='away',linewidth=2) 
plt.plot(np.arange(yyy_coord_lim_new)*abs(yy[1]-yy[1025]),totcurinv_r[:yyy_coord_lim_new]/1e6,'red',label='return',linewidth=2)
#plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_r_500[:leftright_len]/1e6,color='indigo',label='dir in 500 um',linewidth=2) 
#plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_r_500[:leftright_len]/1e6,'orange',label='ret in 500 um',linewidth=2)
fig = plt.gcf()
plt.title('Currents R')
plt.xlabel('r [$\mu$m]')

plt.ylabel('I$_{r}$[MA]', fontweight='bold')
plt.text(1.05,0.1,shot + "\nt=" + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=25, fontweight='bold',bbox=props, horizontalalignment='left', verticalalignment='bottom', transform = ax.transAxes)
leg=plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
leg_lines = leg.get_lines()
plt.setp(leg_lines, linewidth=3)
plt.setp(leg.get_texts(), fontsize='small')
set_size(width, height)
plt.ylim(top=2, bottom=-2)
plt.xlim(left=0, right=y_r_axis_limit)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
    ax.spines[side].set_linewidth(2)
plt.xticks(np.arange(0, yyy_mkm_lim_new+1, 500))
plt.savefig(pathto+'R_current\\'+shot+'_int_Currents_R.jpg',dpi=500,bbox_inches='tight')
plt.close()


full_field=0
field_ring=0
energy_in_slices=list()
for i in range(0,1024):
    for j in range(0,512):
        temp=(2*pi*j*abs(yy[1]-yy[1025])*1e-6)*(abs(yy[1]-yy[1025])*1e-6)*(abs(xx[1]-xx[2])*1e-6)*((field11[512+j,i]*100)**2)/(2.51*10**(-6))
        field_ring=field_ring+temp
    energy_in_slices.append(field_ring)
    full_field=full_field+field_ring
    field_ring=0

f = plt.figure()
ax=f.add_subplot(111)
plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),energy_in_slices[:leftright_len],color='blue',label='Differential B-field energy',linewidth=2) 
fig = plt.gcf()
plt.title('Differential B-field energy')
plt.xlabel('z [$\mu$m]')
#plt.ylim(top=2, bottom=-2)
plt.xlim(left=0, right=z_axis_limit)
plt.ylabel('$dE_{B}$ [J]')
plt.text(0.9,0.9,shot + "\nt=" + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J\n" + '$E_{B}$='+str(round(full_field,2))+'J' , fontsize=25, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='top', transform = ax.transAxes)
#leg=plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
#leg_lines = leg.get_lines()
#plt.setp(leg_lines, linewidth=3)
#plt.setp(leg.get_texts(), fontsize='small')
set_size(width, height)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
    ax.spines[side].set_linewidth(2)
plt.xticks(np.arange(min(xx), z_axis_limit+1, 500))
plt.savefig(pathto+shot+'_Magnetic_field_energy.jpg',dpi=500,bbox_inches='tight')
plt.close()


#CHOOSE VALUE 

yy_cut_for_vector=50
zz_cut_for_vector=200
desired_shape=(64,64)

circrad[:513,:]=-circrad[:513,:] # because the correct current was calculated for 512:
circz1=cv2.resize((circz[yy_cut_for_vector:1024-yy_cut_for_vector,200:1024-zz_cut_for_vector]), desired_shape)
circrad1=cv2.resize((circrad[yy_cut_for_vector:1024-yy_cut_for_vector, 0:1024-zz_cut_for_vector]), desired_shape)
fullcurr1=np.sqrt(circz1**2+circrad1**2)

cut_y_limit=int((max(yy)/512)*(512-yy_cut_for_vector))
cuz_z_limin= (max(xx)/1024)*(1024-zz_cut_for_vector)
#cmap1 = cm.get_cmap('Greys', 10)

zz_mesh, yy_mesh = np.meshgrid(np.linspace(0, cuz_z_limin, num=desired_shape[0]), np.linspace(-cut_y_limit,cut_y_limit, num=desired_shape[1]))

import matplotlib
norm = matplotlib.colors.LogNorm(vmin=1e7,clip=False)
fig, ax = plt.subplots()
q = plt.quiver(zz_mesh, yy_mesh, (circz1/abs(fullcurr1))*(circz1>0), (circrad1/abs(fullcurr1))*(circz1>0), (np.hypot(circz1, circrad1)),cmap=cm.Reds,
         width=0.003, headwidth=3, norm=norm)
q1 = plt.quiver(zz_mesh, yy_mesh, (circz1/abs(fullcurr1))*(circz1<0), (circrad1/abs(fullcurr1))*(circz1<0), (np.hypot(circz1, circrad1)),cmap=cm.Blues,
          width=0.003, headwidth=3, norm=norm)
cb = plt.colorbar(q, norm=norm)
cb1 = plt.colorbar(q1, norm=norm)
cb.set_label(r'|j$_{rz}|$ [A/m$^2]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
#plt.axis('equal')
#ax.set_xticks(np.linspace(0, 1000, 5))
#ax.set_yticks(np.linspace(-900,900, 5))    
axes = plt.gca()
axes.set_ylim([-cut_y_limit-50,cut_y_limit+50])
axes.set_xlim([0,cuz_z_limin+50])
axes.set_aspect(aspect=0.5)
plt.title('Vector current RZ')
plt.xlabel('z [$\mu$m]')
plt.ylabel('r [$\mu$m]')
plt.text(0.95,0.05,shot + "\nt=" + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=25, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
plt.savefig(pathto+shot+'_Current_RZ_all_arrows.jpg',dpi=500,bbox_inches='tight')
plt.close()

norm = matplotlib.colors.LogNorm(vmin=1e7,clip=False)
fig, ax = plt.subplots()
q = ax.quiver(zz_mesh, yy_mesh,(circz1/abs(fullcurr1))*(circz1<0), (circrad1/abs(fullcurr1))*(circz1<0), (np.hypot(circz1, circrad1)),cmap=cm.Blues,
          width=0.003, headwidth=3, norm=norm)
cb = plt.colorbar(q, norm=norm)
cb.set_label(r'|j$_{rz}|$ [A/m$^2]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
plt.title('Vector current RZ - return')
plt.xlabel('z [$\mu$m]')
plt.ylabel('r [$\mu$m]')
axes = plt.gca()
axes.set_ylim([-cut_y_limit-50,cut_y_limit+50])
axes.set_xlim([0,cuz_z_limin+50])
axes.set_aspect(aspect=0.5)
plt.text(0.95,0.05,shot + "\nt=" + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=25, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
plt.savefig(pathto+shot+'_Current_RZ_return_arrows.jpg',dpi=500,bbox_inches='tight')
plt.close()

norm = matplotlib.colors.LogNorm(vmin=1e7,clip=False)
fig, ax = plt.subplots()
q = ax.quiver(zz_mesh, yy_mesh, (circz1/abs(fullcurr1))*(circz1>0), (circrad1/abs(fullcurr1))*(circz1>0), (np.hypot(circz1, circrad1)),cmap=cm.Reds,
          width=0.003, headwidth=3, norm=norm)
cb = plt.colorbar(q, norm=norm)
cb.set_label(r'|j$_{rz}|$ [A/m$^2]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
plt.title('Vector current RZ - direct')
plt.xlabel('z [$\mu$m]')
plt.ylabel('r [$\mu$m]')
axes = plt.gca()
axes.set_ylim([-cut_y_limit-50,cut_y_limit+50])
axes.set_xlim([0,cuz_z_limin+50])
axes.set_aspect(aspect=0.5)
plt.text(0.95,0.05,shot + "\nt=" + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=25, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
plt.savefig(pathto+shot+'_Current_RZ_direct_arrows.jpg',dpi=500,bbox_inches='tight')
plt.close()



resultshape_smaller=result01>2e18
circz = circz*resultshape_smaller
circrad = circrad*resultshape_smaller
fullcurr = fullcurr*resultshape_smaller
totcurdir_z,totcurinv_z=MF.integrate_current(circz, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=False)
totcurdir_r,totcurinv_r=MF.integrate_current_R(circrad, pixel_size_r=abs(yy[1]-yy[1025])*1e-6, pixel_size_z=abs(xx[1]-xx[2])*1e-6,diameter=False)


try:
    os.mkdir(pathto+'SM_Z_current\\')
except:
    print('R current folder already exist')

try:
    os.mkdir(pathto+'SM_R_current\\')
except:
    print('R current folder already exist')


f = plt.figure() 
if Log_switch=='Log':
    norm = colors.LogNorm(1e9, )
    max_order=len(str(int(np.amax(circz))))-1
    tick_max=(np.floor(np.amax(circz)/10**(max_order)))*10**(max_order)
    if tick_max==1e9 or tick_max==1e10 or tick_max==1e11  or tick_max==1e12 or tick_max==1e13:
        tick_max=1e5*tick_max
    curr_max=None
    curr_min=None    
if Log_switch=='Lin':
    norm=None
    curr_max=1e13
    curr_min=0
ax=f.add_subplot(111)
plt.imshow(((cv2.blur(circz*(circz>0),(1,1))))[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=newcm1, norm=norm, vmax=curr_max, vmin=curr_min)
cbar=plt.colorbar()
cbar.ax.tick_params(labelsize=22)
cbar.set_label(r'j$_{z}$ [A/m$^2]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
plt.xlabel('z [$\mu$m]')
plt.ylabel('r [$\mu$m]')
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
if Log_switch=='Log':
    cbar.set_ticks([1e9, 1e10, 1e11, 1e12, 1e13, tick_max])
    cbar.set_ticklabels(["1e9",'1e10', '1e11','1e10', '1e13', "{:.0e}".format(tick_max).replace('e+', 'e')])
for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
    ax.spines[side].set_linewidth(2)
plt.xticks(np.arange(min(xx), max(xx)+1, 250))
plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 200))
plt.title('Direct current density Z', fontsize=22, y=1.08, pad=14 )
axes = plt.gca()
axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
axes.set_xlim([0,z_axis_limit])
plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
plt.savefig(pathto+shot+'_SM_CurrDens_Z_Direct_log.jpg',dpi=500,bbox_inches='tight')
bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
width, height = bbox.width, bbox.height
plt.close()





f = plt.figure() 
if Log_switch=='Log':
    norm = colors.LogNorm(1e9, )
    max_order=len(str(int(-np.amin(circz))))-1
    tick_max=(np.floor(-np.amin(circz)/10**(max_order)))*10**(max_order)
    if tick_max==1e9 or tick_max==1e10 or tick_max==1e11  or tick_max==1e12 or tick_max==1e13:
        tick_max=1e5*tick_max
    curr_max=None
    curr_min=None    
if Log_switch=='Lin':
    norm=None
    curr_max=1e13
    curr_min=0
ax=f.add_subplot(111)
plt.imshow((-1*(cv2.blur(circz*(circz<0),(1,1))))[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=newcm1, norm=norm, vmax=curr_max, vmin=curr_min)
cbar=plt.colorbar()
cbar.ax.tick_params(labelsize=22)
cbar.set_label(r'j$_{z}$ [A/m$^2]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
plt.xlabel('z [$\mu$m]')
plt.ylabel('r [$\mu$m]')
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
    ax.spines[side].set_linewidth(2)
if Log_switch=='Log':
    cbar.set_ticks([1e9, 1e10, 1e11, 1e12, 1e13, tick_max])
    cbar.set_ticklabels(["1e9",'1e10', '1e11','1e12', '1e13', "{:.0e}".format(tick_max).replace('e+', 'e')])
plt.xticks(np.arange(min(xx), max(xx)+1, 500))
plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 250))
plt.title('Return current density Z', fontsize=22, y=1.08, pad=14)
axes = plt.gca()
axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
axes.set_xlim([0,z_axis_limit])
plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
plt.savefig(pathto+shot+'_SM_CurrDens_Z_Return_log.jpg',dpi=500,bbox_inches='tight')
bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
width, height = bbox.width, bbox.height
plt.close()

f = plt.figure()
if Log_switch=='Log':
    norm = colors.LogNorm(1e9, )
    max_order=len(str(int(np.amax(circrad))))-1
    tick_max=(np.floor(np.amax(circrad)/10**(max_order)))*10**(max_order)
    if tick_max==1e9 or tick_max==1e10 or tick_max==1e11  or tick_max==1e12 or tick_max==1e13:
        tick_max=1e5*tick_max
    curr_max=None
    curr_min=None    
if Log_switch=='Lin':
    norm=None
    curr_max=1e13
    curr_min=0
ax=f.add_subplot(111)
plt.imshow(((cv2.blur(circrad*(circrad>0),(1,1))))[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=newcm1, norm=norm, vmax=curr_max, vmin=curr_min)
cbar=plt.colorbar()
cbar.ax.tick_params(labelsize=22)
cbar.set_label(r'j$_{r}$ [A/m$^2]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
plt.xlabel('z [$\mu$m]')
plt.ylabel('r [$\mu$m]')
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
    ax.spines[side].set_linewidth(2)
if Log_switch=='Log':
    cbar.set_ticks([1e9, 1e10, 1e11, 1e12, 1e13, tick_max])
    cbar.set_ticklabels(["1e9",'1e10', '1e11','1e12', '1e13', "{:.0e}".format(tick_max).replace('e+', 'e')])
plt.xticks(np.arange(min(xx), max(xx)+1, 500))
plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 250))
plt.title('Away current density R', fontsize=22, y=1.08, pad=14)
axes = plt.gca()
axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
axes.set_xlim([0,z_axis_limit])
plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
plt.savefig(pathto+shot+'_SM_CurrDens_R_Away_log.jpg',dpi=500,bbox_inches='tight')
bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
width, height = bbox.width, bbox.height
plt.close()

f = plt.figure()
if Log_switch=='Log':
    norm = colors.LogNorm(1e9, )
    max_order=len(str(int(-np.amin(circrad))))-1
    tick_max=(np.floor(-np.amin(circrad)/10**(max_order)))*10**(max_order)
    if tick_max==1e9 or tick_max==1e10 or tick_max==1e11  or tick_max==1e12 or tick_max==1e13:
        tick_max=1e5*tick_max
    curr_max=None
    curr_min=None    
if Log_switch=='Lin':
    norm=None
    curr_max=1e13
    curr_min=0
ax=f.add_subplot(111)
plt.imshow((-1*(cv2.blur(circrad*(circrad<0),(1,1))))[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=newcm1, norm=norm, vmax=curr_max, vmin=curr_min)
cbar=plt.colorbar()
cbar.ax.tick_params(labelsize=22)
cbar.set_label(r'j$_{r}$ [A/m$^2]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
plt.xlabel('z [$\mu$m]')
plt.ylabel('r [$\mu$m]')
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
    ax.spines[side].set_linewidth(2)
if Log_switch=='Log':
    cbar.set_ticks([1e9, 1e10, 1e11, 1e12, 1e13, tick_max])
    cbar.set_ticklabels(["1e9",'1e10', '1e11','1e12', '1e13', "{:.0e}".format(tick_max).replace('e+', 'e')])
plt.xticks(np.arange(min(xx), max(xx)+1, 500))
plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 250))
plt.title('Return current density R', fontsize=22, y=1.08, pad=14 )
axes = plt.gca()
axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
axes.set_xlim([0,z_axis_limit])
plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
plt.savefig(pathto+shot+'_SM_CurrDens_R_Return_log.jpg',dpi=500,bbox_inches='tight')
bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
width, height = bbox.width, bbox.height
plt.close()

A1.save(xx,yy,zz, circz, pathto, shot+'_SM_CurrDens_Z.dat')
A1.save(xx,yy,zz, circrad, pathto, shot+'_SM_CurrDens_R.dat')


f = plt.figure()
ax=f.add_subplot(111)
plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]), np.arange(leftright_len)*abs(xx[1]-xx[2])*0, color='darkgrey')
plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z[:leftright_len]/1e6,color='black',label='dir',linewidth=2) 
plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z[:leftright_len]/1e6,'firebrick',label='ret',linewidth=2)
plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z[:leftright_len]/1e6+totcurinv_z[:leftright_len]/1e6,'green',label='diff',linewidth=2)
fig = plt.gcf()
plt.title('Currents Z')
plt.xlabel('z [$\mu$m]')
plt.ylim(top=1.2, bottom=-1.2)
plt.xlim(left=0, right=z_axis_limit)
plt.ylabel('I$_{z}$[MA]', fontweight='bold')
plt.text(1.1,0.1,shot + "\nt=" + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=25, fontweight='bold',bbox=props, horizontalalignment='left', verticalalignment='bottom', transform = ax.transAxes)
leg=plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
leg_lines = leg.get_lines()
plt.setp(leg_lines, linewidth=3)
plt.setp(leg.get_texts(), fontsize='small')
set_size(width, height)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
    ax.spines[side].set_linewidth(2)
plt.xticks(np.arange(min(xx),z_axis_limit+1, 500))
plt.savefig(pathto+'SM_Z_current\\'+shot+'_SM_Currents_Z.jpg',dpi=500,bbox_inches='tight')
plt.close()

f = plt.figure()
yyy_coord_lim=512
yyy_mkm_lim=max(yy)
yyy_mkm_lim_new=y_r_axis_limit
yyy_coord_lim_new=int((yyy_coord_lim/yyy_mkm_lim)*yyy_mkm_lim_new)
if yyy_coord_lim_new>yyy_coord_lim:
    yyy_coord_lim_new=yyy_coord_lim
    
ax=f.add_subplot(111)
plt.plot(np.arange(yyy_coord_lim_new)*abs(yy[1]-yy[1025]),totcurdir_r[:yyy_coord_lim_new]/1e6,color='blue',label='away',linewidth=2) 
plt.plot(np.arange(yyy_coord_lim_new)*abs(yy[1]-yy[1025]),totcurinv_r[:yyy_coord_lim_new]/1e6,'red',label='return',linewidth=2)
#plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_r_500[:leftright_len]/1e6,color='indigo',label='dir in 500 um',linewidth=2) 
#plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_r_500[:leftright_len]/1e6,'orange',label='ret in 500 um',linewidth=2)
fig = plt.gcf()
plt.title('Currents R')
plt.xlabel('r [$\mu$m]')

plt.ylabel('I$_{r}$[MA]', fontweight='bold')
plt.text(1.05,0.1,shot + "\nt=" + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=25, fontweight='bold',bbox=props, horizontalalignment='left', verticalalignment='bottom', transform = ax.transAxes)
leg=plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
leg_lines = leg.get_lines()
plt.setp(leg_lines, linewidth=3)
plt.setp(leg.get_texts(), fontsize='small')
set_size(width, height)
plt.ylim(top=2, bottom=-2)
plt.xlim(left=0, right=y_r_axis_limit)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
    ax.spines[side].set_linewidth(2)
plt.xticks(np.arange(0, yyy_mkm_lim_new+1, 500))
plt.savefig(pathto+'SM_R_current\\'+shot+'_int_Currents_R.jpg',dpi=500,bbox_inches='tight')
plt.close()


field12 = field11 * resultshape_smaller
full_field=0
field_ring=0
energy_in_slices=list()
for i in range(0,1024):
    for j in range(0,512):
        temp=(2*pi*j*abs(yy[1]-yy[1025])*1e-6)*(abs(yy[1]-yy[1025])*1e-6)*(abs(xx[1]-xx[2])*1e-6)*((field12[512+j,i]*100)**2)/(2.51*10**(-6))
        field_ring=field_ring+temp
    energy_in_slices.append(field_ring)
    full_field=full_field+field_ring
    field_ring=0

f = plt.figure()
ax=f.add_subplot(111)
plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),energy_in_slices[:leftright_len],color='blue',label='Differential B-field energy',linewidth=2) 
fig = plt.gcf()
plt.title('Differential B-field energy')
plt.xlabel('z [$\mu$m]')
#plt.ylim(top=2, bottom=-2)
plt.xlim(left=0, right=z_axis_limit)
plt.ylabel('$dE_{B}$ [J]')
plt.text(0.9,0.9,shot + "\nt=" + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J\n" + '$E_{B}$='+str(round(full_field,2))+'J' , fontsize=25, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='top', transform = ax.transAxes)
#leg=plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
#leg_lines = leg.get_lines()
#plt.setp(leg_lines, linewidth=3)
#plt.setp(leg.get_texts(), fontsize='small')
set_size(width, height)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
    ax.spines[side].set_linewidth(2)
plt.xticks(np.arange(min(xx), z_axis_limit+1, 500))
plt.savefig(pathto+shot+'_SM_Magnetic_field_energy.jpg',dpi=500,bbox_inches='tight')
plt.close()


#CHOOSE VALUE 

yy_cut_for_vector=50
zz_cut_for_vector=200
desired_shape=(64,64)

circrad[:513,:]=-circrad[:513,:] # because the correct current was calculated for 512:
circz1=cv2.resize((circz[yy_cut_for_vector:1024-yy_cut_for_vector,200:1024-zz_cut_for_vector]), desired_shape)
circrad1=cv2.resize((circrad[yy_cut_for_vector:1024-yy_cut_for_vector, 0:1024-zz_cut_for_vector]), desired_shape)
fullcurr1=np.sqrt(circz1**2+circrad1**2)

cut_y_limit=int((max(yy)/512)*(512-yy_cut_for_vector))
cuz_z_limin= (max(xx)/1024)*(1024-zz_cut_for_vector)
#cmap1 = cm.get_cmap('Greys', 10)

zz_mesh, yy_mesh = np.meshgrid(np.linspace(0, cuz_z_limin, num=desired_shape[0]), np.linspace(-cut_y_limit,cut_y_limit, num=desired_shape[1]))

import matplotlib
norm = matplotlib.colors.LogNorm(vmin=1e7,clip=False)
fig, ax = plt.subplots()
q = plt.quiver(zz_mesh, yy_mesh, (circz1/abs(fullcurr1))*(circz1>0), (circrad1/abs(fullcurr1))*(circz1>0), (np.hypot(circz1, circrad1)),cmap=cm.Reds,
         width=0.003, headwidth=3, norm=norm)
q1 = plt.quiver(zz_mesh, yy_mesh, (circz1/abs(fullcurr1))*(circz1<0), (circrad1/abs(fullcurr1))*(circz1<0), (np.hypot(circz1, circrad1)),cmap=cm.Blues,
          width=0.003, headwidth=3, norm=norm)
cb = plt.colorbar(q, norm=norm)
cb1 = plt.colorbar(q1, norm=norm)
cb.set_label(r'|j$_{rz}|$ [A/m$^2]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
#plt.axis('equal')
#ax.set_xticks(np.linspace(0, 1000, 5))
#ax.set_yticks(np.linspace(-900,900, 5))    
axes = plt.gca()
axes.set_ylim([-cut_y_limit-50,cut_y_limit+50])
axes.set_xlim([0,cuz_z_limin+50])
axes.set_aspect(aspect=0.5)
plt.title('Vector current RZ')
plt.xlabel('z [$\mu$m]')
plt.ylabel('r [$\mu$m]')
plt.text(0.95,0.05,shot + "\nt=" + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=25, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
plt.savefig(pathto+shot+'_Current_RZ_all_arrows.jpg',dpi=500,bbox_inches='tight')
plt.close()

norm = matplotlib.colors.LogNorm(vmin=1e7,clip=False)
fig, ax = plt.subplots()
q = ax.quiver(zz_mesh, yy_mesh,(circz1/abs(fullcurr1))*(circz1<0), (circrad1/abs(fullcurr1))*(circz1<0), (np.hypot(circz1, circrad1)),cmap=cm.Blues,
          width=0.003, headwidth=3, norm=norm)
cb = plt.colorbar(q, norm=norm)
cb.set_label(r'|j$_{rz}|$ [A/m$^2]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
plt.title('Vector current RZ - return')
plt.xlabel('z [$\mu$m]')
plt.ylabel('r [$\mu$m]')
axes = plt.gca()
axes.set_ylim([-cut_y_limit-50,cut_y_limit+50])
axes.set_xlim([0,cuz_z_limin+50])
axes.set_aspect(aspect=0.5)
plt.text(0.95,0.05,shot + "\nt=" + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=25, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
plt.savefig(pathto+shot+'_Current_RZ_return_arrows.jpg',dpi=500,bbox_inches='tight')
plt.close()

norm = matplotlib.colors.LogNorm(vmin=1e7,clip=False)
fig, ax = plt.subplots()
q = ax.quiver(zz_mesh, yy_mesh, (circz1/abs(fullcurr1))*(circz1>0), (circrad1/abs(fullcurr1))*(circz1>0), (np.hypot(circz1, circrad1)),cmap=cm.Reds,
          width=0.003, headwidth=3, norm=norm)
cb = plt.colorbar(q, norm=norm)
cb.set_label(r'|j$_{rz}|$ [A/m$^2]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
plt.title('Vector current RZ - direct')
plt.xlabel('z [$\mu$m]')
plt.ylabel('r [$\mu$m]')
axes = plt.gca()
axes.set_ylim([-cut_y_limit-50,cut_y_limit+50])
axes.set_xlim([0,cuz_z_limin+50])
axes.set_aspect(aspect=0.5)
plt.text(0.95,0.05,shot + "\nt=" + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=25, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
plt.savefig(pathto+shot+'_Current_RZ_direct_arrows.jpg',dpi=500,bbox_inches='tight')
plt.close()






j_distr = np.zeros((1024,1024))

#CHOSE CALUE
#FOR CUT VALUE 
I_cross_sec = 5000 #A
radius = 10
calc_radius_max = 511
calc_lenght_max = 1023
const_k=2e-7 #H/A2
length=1024

for i_I in range(512-radius,512):
    for k_I in range(0,length):
        j_distr[i_I,k_I]=I_cross_sec/(3.14*(radius*py)**2)#   A/m2   7.7*1e15/(2*radius)#*random.random()  #Assuming 
j_distr[512:,:]=j_distr[:512,:][::-1]

j_distr[:, :300] = 0 

J_new = j_distr + circz



f = plt.figure() 
if Log_switch=='Log':
    norm = colors.LogNorm(1e9, )
    max_order=len(str(int(np.amax(J_new))))-1
    tick_max=(np.floor(np.amax(J_new)/10**(max_order)))*10**(max_order)
    if tick_max==1e9 or tick_max==1e10 or tick_max==1e11  or tick_max==1e12 or tick_max==1e13:
        tick_max=1e5*tick_max
    curr_max=None
    curr_min=None    
if Log_switch=='Lin':
    norm=None
    curr_max=1e13
    curr_min=0
ax=f.add_subplot(111)
plt.imshow(((cv2.blur(J_new*(J_new>0),(1,1))))[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=newcm1, norm=norm, vmax=curr_max, vmin=curr_min)
cbar=plt.colorbar()
cbar.ax.tick_params(labelsize=22)
cbar.set_label(r'j$_{z}$ [A/m$^2]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
plt.xlabel('z [$\mu$m]')
plt.ylabel('r [$\mu$m]')
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
if Log_switch=='Log':
    cbar.set_ticks([1e9, 1e10, 1e11, 1e12, 1e13, tick_max])
    cbar.set_ticklabels(["1e9",'1e10', '1e11','1e10', '1e13', "{:.0e}".format(tick_max).replace('e+', 'e')])
for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
    ax.spines[side].set_linewidth(2)
plt.xticks(np.arange(min(xx), max(xx)+1, 250))
plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 200))
plt.title('Direct current density Z', fontsize=22, y=1.08, pad=14 )
axes = plt.gca()
axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
axes.set_xlim([0,z_axis_limit])
plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
plt.savefig(pathto+shot+'_SM_CurrDens_Z_Direct_log.jpg',dpi=500,bbox_inches='tight')
bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
width, height = bbox.width, bbox.height
plt.close()


@njit(parallel=True)
def curr_to_field_circul(j_distr):
    B_from_current=np.zeros((1024,1024))
    for i in prange(512+1, 512+calc_radius_max):
          #print(i)
          for k in range(calc_lenght_max):
              I_summa = 0
              for i_ring in range(512, i):
                  I_summa += j_distr[i_ring, k]*2*math.pi*(i_ring-512+0.5)*py*px     
              B_from_current[i,k] =  const_k * I_summa / ((i-512) * py)
              #print(I_summa)
    B_from_current[:512,:]=B_from_current[512:,:][::-1] # Tesla
    return(B_from_current)
            
B_new = curr_to_field_circul(circz) / 100

y_r_axis_limit = 1100
f = plt.figure()
ax=f.add_subplot(111)
if Log_switch=='Log':
    norm = colors.LogNorm(0.01, )
    max_order=len(str(int(np.amax(B_new))))-1
    tick_max=int((np.floor(np.amax(B_new)/10**(max_order)))*10**(max_order))
    if tick_max==0.01 or tick_max==0.03 or tick_max==0.1  or tick_max==0.3 or tick_max==1 or tick_max==3:
        tick_max=1e5*tick_max
    B_new=B_new*(B_new>0)
    field_max=20
    field_min=None    
if Log_switch=='Lin':
    norm=None
    field_max=8
    field_min=0
plt.imshow((B_new)[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=newcm1, vmax=field_max, vmin=field_min, norm=norm)
cbar = plt.colorbar()
if Log_switch=='Log':
    cbar.set_ticks([0.01, 0.03, 0.1, 0.3,  1, 3, tick_max])
    cbar.set_ticklabels(["0.01",'0.03', '0.1','0.3', '1', "3", str(tick_max)])
cbar.ax.tick_params(labelsize=22, which='minor', width=2, length=5)
cbar.ax.tick_params(labelsize=22, which='major', width=2, length=5)
cbar.set_label(r'$B_{\varphi}$ [MG]', labelpad=-55, y=1.06, rotation=0, fontweight='bold')
plt.xlabel('z [$\mu$m]')
plt.ylabel('r [$\mu$m]')
plt.title('B field', fontsize=22, y=1.01 )
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
    ax.spines[side].set_linewidth(2)
plt.xticks(np.arange(min(xx), max(xx)+1, 250))
plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 200))
axes = plt.gca()
axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
axes.set_xlim([0,z_axis_limit])
plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
plt.savefig(pathto+shot+'_Field_orig_cut_log.png',dpi=500,bbox_inches='tight')
plt.close()

B_new = curr_to_field_circul(J_new) / 100

y_r_axis_limit = 1100
f = plt.figure()
ax=f.add_subplot(111)
if Log_switch=='Log':
    norm = colors.LogNorm(0.01, )
    max_order=len(str(int(np.amax(B_new))))-1
    tick_max=int((np.floor(np.amax(B_new)/10**(max_order)))*10**(max_order))
    if tick_max==0.01 or tick_max==0.03 or tick_max==0.1  or tick_max==0.3 or tick_max==1 or tick_max==3:
        tick_max=1e5*tick_max
    B_new=B_new*(B_new>0)
    field_max=20
    field_min=None    
if Log_switch=='Lin':
    norm=None
    field_max=8
    field_min=0
plt.imshow((B_new)[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=newcm1, vmax=field_max, vmin=field_min, norm=norm)
cbar = plt.colorbar()
if Log_switch=='Log':
    cbar.set_ticks([0.01, 0.03, 0.1, 0.3,  1, 3, tick_max])
    cbar.set_ticklabels(["0.01",'0.03', '0.1','0.3', '1', "3", str(tick_max)])
cbar.ax.tick_params(labelsize=22, which='minor', width=2, length=5)
cbar.ax.tick_params(labelsize=22, which='major', width=2, length=5)
cbar.set_label(r'$B_{\varphi}$ [MG]', labelpad=-55, y=1.06, rotation=0, fontweight='bold')
plt.xlabel('z [$\mu$m]')
plt.ylabel('r [$\mu$m]')
plt.title('B field', fontsize=22, y=1.01 )
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tick_params(axis='both', which='minor', labelsize=20)
for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
    ax.spines[side].set_linewidth(2)
plt.xticks(np.arange(min(xx), max(xx)+1, 250))
plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 200))
axes = plt.gca()
axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
axes.set_xlim([0,z_axis_limit])
plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
plt.savefig(pathto+shot+'_Field_addedcurrent_10kA_log.png',dpi=500,bbox_inches='tight')
plt.close()