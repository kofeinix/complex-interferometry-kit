# -*- coding: utf-8 -*-
"""
Created on Sun Nov  1 21:50:37 2020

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


def run_batch_file(file_path):
    p1=Popen(file_path,creationflags=subprocess.CREATE_NEW_CONSOLE)
    p1.wait()
    
def check_axis(input_file, real_axis, axis):
    N,M=np.shape(input_file)
    print('shift is', axis-real_axis)
    for i in range(0,N,1):
        input_file[:,i]=scipy.ndimage.interpolation.shift(input_file[:,i], axis-real_axis, order=3)
    return(input_file)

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
        
    
pathto='K:\\Work\\PALS\\52992\\52992-raw_cropped_interferograms\\3\\down\\'
shot='52992_1'
d12=430 #ps
d23=385 #ps
delay=-100#+d12#+d23 #ps
Energy=452
Shift=0
axis=512
init_angle='2'
try:
    os.mkdir(pathto+'Tomasz_Current\\')
except:
    print('already exist')


angle1,_,_,_=A1.readfile(pathto,shot+'_Angle.dat', error=False)

#angle=np.loadtxt(pathto+shot+'_Angle.dat')
#angle1=A1.fitto1024_new(angle,mode='0')
#angle1,coeffy,coeffz=A1.stretch_1024(angle)


angle=check_axis(angle1, 511.5, 512) #CHECK AXIS AND SHIFT TO 511-512
angle1=angle

#phase,_,_,_=A1.readfile(pathto,shot+'Ph-S(1024).dat', error=False, t_shape=np.shape(angle))
phase=np.loadtxt(pathto+shot+'_Phase.dat')

density,xx,yy,zz=A1.readfile(pathto,shot+'DM.dat', error=False, t_shape=np.shape(angle))
result01=A1.fitto1024_new(density,mode='0')

#result01=check_axis(result01, 511.5,511.5) #CHECK AXIS AND SHIFT TO 511-512

resultshape=result01>1e18
resultradcont=A1.findrad_outofshape(resultshape)


N=1024
axis=512
S1,Sleft,Sleft1,Sright,Sright1,Snorm=MF.findSknownaxis1(np.roll(angle1,Shift,axis=0),1024,-1,axis,resultradcont,ignoreborder=True, FuncShift=result01, shift='No_Shift')        #Gauss_Shift, No_Shift, Uniform_Shift or Phase_Shift, line_through_zero
Sright=-Sright
Sright1=-Sright1

print('Which part, up or low? Type 0 for up, type 1 for low')
part=['up','low']

#unputpart=int(input())
unputpart=0 # USING ONLY UPPER HALF
part=part[unputpart]

if part=='low':
    Spart=Sright
    Spart1=Sright1

if part=='up':
    Spart=Sleft
    Spart1=Sleft1


#Spart1[int(N/2)-15:int(N/2)+1+15,:]=cv2.blur(Spart1[int(N/2)-15:int(N/2)+1+15,:],(9,9))
#Spart1[:,:]=cv2.blur(Spart1[:,:],(3,3))

for i in range(0,N,1):
    Spart1[:,i]=scipy.ndimage.interpolation.shift(Spart1[:,i], -0.5, order=3)
    Spart[:,i]=scipy.ndimage.interpolation.shift(Spart[:,i], -0.5, order=3)

A1.save(xx,yy,zz, Spart, pathto, shot+'_Angle_Modified.dat')
A1.save(xx,yy,zz, Spart1, pathto, shot+'_Angle_Normalized.dat')

props = dict(boxstyle='round', facecolor='white', alpha=1)


'''
from matplotlib import rc
rc('text', usetex=True)
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "Times",
    "font.serif": ["Palatino"],
})
'''
f = plt.figure()
ax=f.add_subplot(111)
plt.imshow(((cv2.blur(angle1,(1,1))))[:,:512],extent=[np.amin(xx),np.amax(xx)/2,np.amin(yy),np.amax(yy)],cmap=cm.seismic, vmax=0.03, vmin=-0.03)
cbar=plt.colorbar()
cbar.ax.tick_params(labelsize=22)
plt.title('Original angle', fontsize=22 )
cbar.set_label(r'$\varphi$ [rad]', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
plt.xlabel('z [$\mu$m]')
plt.ylabel('y [$\mu$m]')
plt.tick_params(axis='both', which='major', labelsize=24)
plt.tick_params(axis='both', which='minor', labelsize=24)
plt.text(0.5,0.9,"t=" + str(delay) + " ps", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.3,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.8, 0.1, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.3,0.2, r'$\varphi_0$='+str(init_angle)+'$^o$', fontsize=30,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.savefig(pathto+shot+'_OriginalAngle.jpg',dpi=500,bbox_inches='tight')
plt.close()

f = plt.figure()
ax=f.add_subplot(111)
plt.imshow(((cv2.blur(Spart,(1,1))))[:,:512],extent=[np.amin(xx),np.amax(xx)/2,np.amin(yy),np.amax(yy)],cmap=cm.seismic, vmax=0.03, vmin=-0.03 )
cbar=plt.colorbar()
cbar.ax.tick_params(labelsize=22)
plt.title('Modified angle', fontsize=22 )
cbar.set_label(r'$\varphi$ [rad]', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
plt.xlabel('z [$\mu$m]')
plt.ylabel('y [$\mu$m]')
plt.tick_params(axis='both', which='major', labelsize=24)
plt.tick_params(axis='both', which='minor', labelsize=24)
plt.text(0.5,0.9,"t=" + str(delay) + " ps", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.3,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.8, 0.1, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.3,0.2, r'$\varphi_0$='+str(init_angle)+'$^o$', fontsize=30,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.savefig(pathto+shot+'_ModAngle.jpg',dpi=500,bbox_inches='tight')
plt.close()

f = plt.figure()
ax=f.add_subplot(111)
norm = colors.LogNorm(1e18, 5e19)
plt.imshow(((cv2.blur(density,(1,1))))[:,:512],extent=[np.amin(xx),np.amax(xx)/2,np.amin(yy),np.amax(yy)],cmap=cm.seismic)
cbar = plt.colorbar()
cbar.ax.tick_params(labelsize=22, which='minor', width=2, length=5)
cbar.ax.tick_params(labelsize=22, which='major', width=2, length=5)
plt.title('Plasma density', fontsize=22 )
cbar.set_label(r'$n_e [cm^{-3}]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
plt.xlabel('z [$\mu$m]')
plt.ylabel('y [$\mu$m]')
plt.tick_params(axis='both', which='major', labelsize=24)
plt.tick_params(axis='both', which='minor', labelsize=24)
plt.text(0.5,0.9,"t=" + str(delay) + " ps", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.3,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.8, 0.1, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.savefig(pathto+shot+'_Density.jpg',dpi=500,bbox_inches='tight')
plt.close()

f = plt.figure()
ax=f.add_subplot(111)
plt.imshow(((cv2.blur(phase,(1,1))))[:,:512],extent=[np.amin(xx),np.amax(xx)/2,np.amin(yy),np.amax(yy)],cmap=cm.seismic, vmin=0, vmax=8)
cbar = plt.colorbar()
cbar.ax.tick_params(labelsize=22, which='minor', width=2, length=5)
cbar.ax.tick_params(labelsize=22, which='major', width=2, length=5)
plt.title('Phase', fontsize=22 )
cbar.set_label(r'$rad/2\pi$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
plt.xlabel('z [$\mu$m]')
plt.ylabel('y [$\mu$m]')
plt.tick_params(axis='both', which='major', labelsize=24)
plt.tick_params(axis='both', which='minor', labelsize=24)
plt.text(0.5,0.9,"t=" + str(delay) + " ps", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.3,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.8, 0.1, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.savefig(pathto+shot+'_Phase.jpg',dpi=500,bbox_inches='tight')
plt.close()


Abel_Soft='K:\\Work\\PALS\\AgnieszkaSoftware\\AbelFFTC-for_Iurii\\AbelFFTC-for_Iurii\\'
A1.save(xx,yy,zz, cv2.blur(Spart1,((1,1))), Abel_Soft, shot+'_Angle_Normalized.dat')

with open(Abel_Soft+'AbelFFTC.bat','w') as f:
    f.write('cd '+Abel_Soft+ '\n'+
            'START /WAIT '+'AbelFFTC.exe '+shot+'_Angle_Normalized.dat '+shot+'_Angle_Abelized.dat '+'gk_array1024.dat '+ str(int(-yy[0]+yy[-1]))+' '+str(int(np.amax(xx)))+' 808 dist-B.txt to_del1.dat to_del2.dat to_del3.dat to_del4.dat 500 0 3751 10 0 4000 4000 neg')
    f.close()
run_batch_file(Abel_Soft+'AbelFFTC.bat')

shutil.copy2(Abel_Soft+shot+'_Angle_Abelized.dat', pathto+shot+'_Angle_Abelized.dat')
result000_like_dens,_,_,_=A1.readfile(pathto,shot+'_Angle_Abelized.dat', error=False)

#result000,result000_like_dens2=PI.calculus_abel_magnetic(cv2.blur(Sleft1,(1,1)),1024,1024,2,256,0,resultradcont,ignoreborder=True)
#result000_like_dens2=cv2.blur(result000_like_dens2,(10,10))

for i in range(0,1024,1):
    result000_like_dens[:,i]=scipy.ndimage.interpolation.shift(result000_like_dens[:,i], 0.5, order=3)
    result01[:,i]=scipy.ndimage.interpolation.shift(result01[:,i], 0.5, order=3)

field2=MF.calculate_field(result000_like_dens,result01,resultradcont, ignoreborder=True)
field11=field2*resultshape

leftright_len=400
updown_len=1024*3/4
updown_delta=int((1024-updown_len)/2)

field11[:,700:]=0

f = plt.figure()
ax=f.add_subplot(111)
plt.imshow((field11)[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx)*leftright_len/1024,np.amin(yy)*(updown_len)/1024,np.amax(yy)*(updown_len)/1024],cmap=cm.seismic, vmax=2, vmin=-2)
cbar=plt.colorbar()
cbar.ax.tick_params(labelsize=22)
cbar.set_label(r'$B_{\varphi}$ [MG]', labelpad=-55, y=1.06, rotation=0, fontweight='bold')
plt.xlabel('z [$\mu$m]')
plt.ylabel('r [$\mu$m]')
plt.title('B field', fontsize=22 )
plt.tick_params(axis='both', which='major', labelsize=24)
plt.tick_params(axis='both', which='minor', labelsize=24)
plt.text(0.5,0.9,"t=" + str(delay) + " ps", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.3,0.05,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.2, 0.125, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.savefig(pathto+shot+'_Field2222.pdf',dpi=1000,bbox_inches='tight')
plt.close()

for i in range(0,1024,1):
    field11[:,i]=scipy.ndimage.interpolation.shift(field11[:,i], -0.5, order=3)
A1.save(xx,yy,zz, field11, pathto, shot+'_Field.dat')

circz,circrad,fullcurr=MF.curDens(field11,resultradcont, pixel_size=abs(yy[1]-yy[1025])*1e-6)

import math
totcurdir_z,totcurinv_z=MF.integrate_current(circz, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=False)
totcurdir_rz,totcurinv_rz=MF.integrate_current(fullcurr, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=False)
totcurdir_r,totcurinv_r=MF.integrate_current(circrad, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=False)
for i in range(0,1024):
    if math.isfinite(totcurdir_z[i])==False:
        totcurdir_z[i]=0
    if math.isfinite(totcurinv_z[i])==False:
        totcurinv_z[i]=0
    if math.isfinite(totcurdir_rz[i])==False:
        totcurdir_rz[i]=0
    if math.isfinite(totcurinv_rz[i])==False:
        totcurinv_rz[i]=0
    if math.isfinite(totcurdir_r[i])==False:
        totcurdir_r[i]=0
    if math.isfinite(totcurinv_r[i])==False:
        totcurinv_r[i]=0
        
f = plt.figure()
ax=f.add_subplot(111)
plt.imshow(((cv2.blur(fullcurr,(1,1))))[updown_delta:1024-updown_delta,:leftright_len][:,:512],extent=[np.amin(xx),np.amax(xx)/2,np.amin(yy),np.amax(yy)],cmap=cm.seismic, vmax=1e13, vmin=-1e13)
cbar=plt.colorbar()
cbar.ax.tick_params(labelsize=22)
cbar.set_label(r'j$_{rz}$ [A/m$^2]$', labelpad=-55, y=1.09, rotation=0, fontweight='bold')
plt.xlabel('z [$\mu$m]')
plt.ylabel('r [$\mu$m]')
plt.tick_params(axis='both', which='major', labelsize=24)
plt.tick_params(axis='both', which='minor', labelsize=24)
plt.title('Current density', fontsize=22 )
plt.text(0.5,0.9,"t=" + str(delay) + " ps", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.3,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.8, 0.1, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.savefig(pathto+shot+'_CurrDens.jpg',dpi=500,bbox_inches='tight')
bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
width, height = bbox.width, bbox.height
plt.close()

A1.save(xx,yy,zz, fullcurr, pathto, shot+'_CurrDens_RZ.dat')
A1.save(xx,yy,zz, circz, pathto, shot+'_CurrDens_Z.dat')
A1.save(xx,yy,zz, circrad, pathto, shot+'_CurrDens_R.dat')

f = plt.figure()
ax=f.add_subplot(111)
plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z[:leftright_len],color='blue',label='direct') 
plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z[:leftright_len],'red',label='return')
fig = plt.gcf()
plt.title('Currents Z')
plt.xlabel('z [$\mu$m]')
plt.ylim(top=2e6, bottom=-2e6)
plt.xlim(left=0)
plt.ylabel('I$_{z}$[A/m$^2$]', fontweight='bold')
plt.legend(fontsize=25, loc="upper right")
plt.text(0.7,0.8,"t=" + str(delay) + " ps", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.3,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.8, 0.1, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
set_size(width, height)
plt.savefig(pathto+shot+'_Currents_Z.jpg',dpi=500,bbox_inches='tight')
plt.close()

f = plt.figure()
ax=f.add_subplot(111) 
plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_rz[:leftright_len],color='blue',label='direct') 
plt.title('Currents RZ')
plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_rz[:leftright_len],'red',label='return')
fig = plt.gcf()
plt.ylim(top=2e6, bottom=-2e6)
plt.xlim(left=0)
plt.xlabel('z [$\mu$m]')
plt.ylabel('I$_{rz}$[A/m$^2$]', fontweight='bold')
plt.legend(fontsize=25, loc="upper right")
plt.text(0.7,0.8,"t=" + str(delay) + " ps", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.3,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.8, 0.1, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
set_size(width, height)
plt.savefig(pathto+shot+'_Currents_RZ.jpg',dpi=500,bbox_inches='tight')
plt.close()

f = plt.figure()
ax=f.add_subplot(111) 
plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_r[:leftright_len],color='blue',label='direct') 
plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_r[:leftright_len],'red',label='return')
fig = plt.gcf()
plt.title('Currents R')
plt.ylim(top=2e6, bottom=-2e6)
plt.xlim(left=0)
plt.xlabel('z [$\mu$m]')
plt.ylabel('I$_{r}$[A/m$^2$]', fontweight='bold')
plt.text(0.7,0.8,"t=" + str(delay) + " ps", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.3,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.8, 0.1, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.legend(fontsize=25, loc="upper right")
set_size(width, height)
plt.savefig(pathto+shot+'_Currents_R.jpg',dpi=500,bbox_inches='tight')
plt.close()


totcurdir_z_dim,totcurinv_z_dim=MF.integrate_current(circz, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=300e-6) #diameter in m
totcurdir_rz_dim,totcurinv_rz_dim=MF.integrate_current(fullcurr, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=300e-6)
totcurdir_r_dim,totcurinv_r_dim=MF.integrate_current(circrad, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=300e-6)
for i in range(0,1024):
    if math.isfinite(totcurdir_z_dim[i])==False:
        totcurdir_z_dim[i]=0
    if math.isfinite(totcurinv_z_dim[i])==False:
        totcurinv_z_dim[i]=0
    if math.isfinite(totcurdir_rz_dim[i])==False:
        totcurdir_rz_dim[i]=0
    if math.isfinite(totcurinv_rz_dim[i])==False:
        totcurinv_rz_dim[i]=0
    if math.isfinite(totcurdir_r_dim[i])==False:
        totcurdir_r_dim[i]=0
    if math.isfinite(totcurinv_r_dim[i])==False:
        totcurinv_r_dim[i]=0
f = plt.figure()
ax=f.add_subplot(111)
plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z_dim[:leftright_len],color='blue',label='direct') 
plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z_dim[:leftright_len],'red',label='return')
fig = plt.gcf()
plt.title('Currents Z in d=300um')
plt.xlabel('z [$\mu$m]')
plt.ylim(top=3e5, bottom=-3e5)
plt.xlim(left=0)
plt.ylabel('I$_{z}$[A/m$^2$]', fontweight='bold')
plt.legend(fontsize=25, loc="upper right")
plt.text(0.7,0.8,"t=" + str(delay) + " ps", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.3,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.8, 0.1, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
set_size(width, height)
plt.savefig(pathto+shot+'_Currents_Z_d=300um.jpg',dpi=500,bbox_inches='tight')
plt.close()

f = plt.figure()
ax=f.add_subplot(111) 
plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_rz_dim[:leftright_len],color='blue',label='direct') 
plt.title('Currents RZ in d=300um')
plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_rz_dim[:leftright_len],'red',label='return')
fig = plt.gcf()
plt.ylim(top=3e5, bottom=-3e5)
plt.xlim(left=0)
plt.xlabel('z [$\mu$m]')
plt.ylabel('I$_{rz}$[A/m$^2$]', fontweight='bold')
plt.legend(fontsize=25, loc="upper right")
plt.text(0.7,0.8,"t=" + str(delay) + " ps", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.3,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.8, 0.1, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
set_size(width, height)
plt.savefig(pathto+shot+'_Currents_RZ_d=300um.jpg',dpi=500,bbox_inches='tight')
plt.close()

f = plt.figure()
ax=f.add_subplot(111) 
plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_r_dim[:leftright_len],color='blue',label='direct') 
plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_r_dim[:leftright_len],'red',label='return')
fig = plt.gcf()
plt.title('Currents R in d=300um')
plt.ylim(top=3e5, bottom=-3e5)
plt.xlim(left=0)
plt.xlabel('z [$\mu$m]')
plt.ylabel('I$_{r}$[A/m$^2$]', fontweight='bold')
plt.text(0.7,0.8,"t=" + str(delay) + " ps", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.3,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.text(0.8, 0.1, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
plt.legend(fontsize=25, loc="upper right")
set_size(width, height)
plt.savefig(pathto+shot+'_Currents_R, d=300um.jpg',dpi=500,bbox_inches='tight')
plt.close()


Current_Soft='K:\\Work\\PALS\\AgnieszkaSoftware\\Current\\'
A1.save(xx,yy,zz, field11, Current_Soft, shot+'_Field.dat')

with open(Current_Soft+'CURRENT_limR.bat','w') as f:
    f.write('cd '+Current_Soft+ '\n'+
            '# 1: input Bfield file, 2: keep(1) or not(0) the window up after calc, 3: min radius, 4: max radius'+ '\n'+
            'START /WAIT CURRENT_limR.exe '+shot+'_Field.dat 1 0 '+str(np.amax(yy)))
    f.close()
run_batch_file(Current_Soft+'CURRENT_limR.bat')


onlyfiles = [f for f in listdir(Current_Soft) if isfile(join(Current_Soft, f))]
for file in onlyfiles:
    set1 = set(file)
    set2 = set(shot)
    if (set2.issubset(set1)):
        print(file)
        shutil.copy2(Current_Soft+file, pathto+'Tomasz_Current\\')
for file in onlyfiles:
    if (file)==shot+'_Field-j_(TOTzr)-DIRECT.dat':
        print('plotting direct')
        TomDirect,_,_,_=A1.readfile(pathto+'Tomasz_Current\\',file, error=False)  
        f = plt.figure()
        ax=f.add_subplot(111) 
        plt.imshow(((cv2.blur(TomDirect,(1,1))))[updown_delta:1024-updown_delta,:leftright_len][:,:512],extent=[0,(leftright_len*abs(xx[1]-xx[2]))/2,-((1024-updown_delta)/2)*abs(yy[1]-yy[1025]),((1024-updown_delta)/2)*abs(yy[1]-yy[1025])],cmap=cm.seismic, vmax=1e13, vmin=-1e13)
        cbar=plt.colorbar()
        cbar.ax.tick_params(labelsize=22)
        cbar.set_label(r'j [A/m$^2]$', labelpad=-55, y=1.09, rotation=0, fontweight='bold')
        plt.xlabel('z [$\mu$m]')
        plt.ylabel('r [$\mu$m]')
        plt.title('Direct current density', fontsize=22 )
        plt.tick_params(axis='both', which='major', labelsize=24)
        plt.tick_params(axis='both', which='minor', labelsize=24)
        plt.text(0.7,0.8,"t=" + str(delay) + " ps", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.3,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.8, 0.1, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.savefig(pathto+shot+'_DirectCurrDens.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
    if (file)==shot+'_Field-j_(TOTzr)-RETURN.dat':
        print('plotting return')
        f = plt.figure()
        ax=f.add_subplot(111) 
        TomReturn,_,_,_=A1.readfile(pathto+'Tomasz_Current\\',file, error=False)  
        plt.imshow(((cv2.blur(-TomReturn,(1,1))))[updown_delta:1024-updown_delta,:leftright_len][:,:512],extent=[0,(leftright_len*abs(xx[1]-xx[2]))/2,-((1024-updown_delta)/2)*abs(yy[1]-yy[1025]),((1024-updown_delta)/2)*abs(yy[1]-yy[1025])],cmap=cm.seismic, vmax=1e13, vmin=-1e13)
        cbar=plt.colorbar()
        cbar.ax.tick_params(labelsize=22)
        cbar.set_label(r'j [A/m$^2]$', labelpad=-55, y=1.09, rotation=0, fontweight='bold')
        plt.xlabel('z [$\mu$m]')
        plt.ylabel('r [$\mu$m]')
        plt.title('Return current density', fontsize=22 )
        plt.tick_params(axis='both', which='major', labelsize=24)
        plt.tick_params(axis='both', which='minor', labelsize=24)
        plt.text(0.7,0.8,"t=" + str(delay) + " ps", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.3,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.8, 0.1, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.savefig(pathto+shot+'_ReturnCurrDens.jpg',dpi=500,bbox_inches='tight')
        plt.close()
                
for file in onlyfiles:
    set1 = set(file)
    set2 = set(shot)
    if (set2.issubset(set1)):
        print('del')
        os.remove(Current_Soft+file)










