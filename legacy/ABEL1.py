# -*- coding: utf-8 -*-
"""
Created on Wed May 30 00:33:43 2018

@author: Vladimir
"""

# -*- coding: utf-8 -*-
"""
Created on Sat May 19 21:02:20 2018

@author: Кочетков Юрий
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
from skimage import io
import scipy



def readfile(pathto,filename, error=False, t_shape=None):
    x, y, z = np.loadtxt(pathto+filename, unpack=True)
#   x, y, z = np.loadtxt('K:\\52992\\52992_3\\Aga_Angle\\Corr\\s\\-\\result_corr_s-.dat', unpack=True)
    #plt.imshow(np.array(z).reshape(N,N),cmap=My_Colormaps.my_inv,extent=[0,np.amax(xline),np.amin(yline),np.amax(yline)])
    #plt.colorbar()
    #plt.savefig('K:\\Work\\PALS\\52991\\2\\52991_2_Aga\\52991_2_PhaseAbel.png',dpi=300,bbox_inches='tight') 

    for i in range(1,len(x),1):
        if x[i]==x[0]:
            N=i
            break
    M=int(len(z)/N)

    if (error==True):
        if N!=256 and N!=512 and N!=1024:
            correct_lenght=np.abs(np.subtract([N,N,N],[256,512,1024]))
            mymin = np.min(correct_lenght)
            min_positions = [i for i, x in enumerate(correct_lenght) if x == mymin]
            z=np.append(z,np.zeros([256,512,1024][min_positions[0]]))
            N=([256,512,1024][min_positions[0]])
    
    print('Imported! Processing...')
    cut2=np.zeros((M,N))
    xline=x[0:N]
    yline=y[0:M*N:N]

    print('Plotting image...')

    m=0
    for i in range(0,M,1):
        for k in range(0,N,1):
            cut2[i,k]=z[m]
        #if k==255:
            #print(m,k)
            m=m+1
    um.show_new_image(cut2,1)
    
    for i in range(0,np.shape(cut2)[0],1):
        for j in range(0,np.shape(cut2)[1],1):
            if math.isfinite(cut2[i,j])==False:
                cut2[i,j]=0   
                
    return(cut2,x,y,z)   

def stretch_1024(array):
    M,N=np.shape(array)
    if (M,N)==(1024,1024):
        print('already shaped')
        return(array,None,None)
            
    cut2=cv2.resize(array, (1024,1024))
    um.show_new_image(cut2,1)
    return(cut2,1024/M, 1024/N)

    
def fitto1024(array):
    N,M=np.shape(array)
    array1024=np.zeros((1024,1024))
    dN=1024-N
    dM=1024-M
    corr_even=1024-2*int(dN/2)-N
    array1024[int(dN/2):1024-int(dN/2)-corr_even,0:1024-int(dM)]=array
    um.show_new_image(array1024,1)
    for i in range(0,N,1):
        if array1024[int(dN/2)+i,20]==array1024[int(dN/2)+i+1,20]!=0:
            print('Ось между',int(dN/2)+i,' и', int(dN/2)+i+1, ' пикселями')
        if array1024[int(dN/2)+i,20]==array1024[int(dN/2)+i+2,20]!=0:
            print('Ось на',int(dN/2)+i+1,' пикселе')
            if (int(dN/2)+i+1)==511:
                for i in range(0,N,1):
                    array1024[:,i]=scipy.ndimage.interpolation.shift(array1024[:,i], +0.5, order=3)
                print('Corrected t0 between 511 and 512')

    return(array1024)

def fitto1024_new(array,mode):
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
    
    array1024[int(dN/2):1024-int(dN/2),0:1024-int(dM)]=array
    um.show_new_image(array1024,1)


    return(array1024)

    
def findrad_outofshape(resultshape):
    resultradcont=np.zeros_like(resultshape)   
    N,M=np.shape(resultshape)        
    for i in range(0,M-1,1):
        for j in range (0,N-1,1):
            if ((resultshape[j,i]!=1) and (resultshape[j+1,i]==1)) or ((resultshape[j-1,i]==1) and (resultshape[j,i]!=1)):
                resultradcont[j,i]=1
    for i in range(0,N-1,1):
        for j in range (0,M-1,1):
            if ((resultshape[i,j]!=1) and (resultshape[i,j+1]==1)) or ((resultshape[i,j-1]==1) and (resultshape[i,j]!=1)):
                resultradcont[i,j]=1   
    plt.imshow(resultradcont)
    return(resultradcont)
    
def save(xx,yy,zz, array, pathto, name, step1=1024):
    
    NN, NN1 = np.shape(array)
    if NN!=1024 or NN1!=1024:
        NN=NN1=(sqrt(len(zz)))
        if not NN.is_integer():
            NN=step1
            NN1=int(len(zz)/step1)
    elif (sqrt(len(zz)))!=1024:
        difference=1024*1024-len(zz)
        zz=np.append(zz, np.zeros((1,int(difference/2))))
        zz=np.append(np.zeros((1,int(difference/2))), zz)
        xx=np.append(xx,xx[0:1024])
        yy=np.append(yy, (abs(yy[1024]-yy[0])+yy[-1])*np.ones((1,1024)))
                
    print('Saving dat file... Warning - input file override. If you want to use inputs - launch code again')
    znew=np.zeros_like(zz)
    m=0
    for i in range(0,int(NN1),1):
        for k in range (0, int(NN),1):
            znew[m]=(array)[i,k]
            m=m+1
 
    out=np.zeros((NN*NN1,3))
    out[:,0]=xx.transpose()
    out[:,1]=yy.transpose()
    out[:,2]=znew.transpose()
    np.savetxt(pathto+name,out, fmt='%.5e')
    print('Dat file saved!') 
    
def save_odd(xx,yy,zz, array, pathto, name):
    NN=int(sqrt(len(zz)))
    print('Saving dat file... Warning - input file override. If you want to use inputs - launch code again')
    znew=np.zeros_like(zz[:-1024])
    m=0
    for i in range(0,NN-1,1):
        for k in range (0, NN,1):
            znew[m]=(array)[i,k]
            m=m+1
    yy=yy[:-1024]
    xx=xx[:-1024]
    out=np.zeros((NN*(NN-1),3))
    out[:,0]=xx.transpose()
    out[:,1]=yy.transpose()
    out[:,2]=znew.transpose()
    np.savetxt(pathto+name,out, fmt='%.5e')
    print('Dat file saved!')     
    
def start():
    cut1=np.zeros((1024,1024))
    density,xx,yy,zz=readfile(pathto,'\\3\\54664_3DM-S.txt', error=False)
    resultradcont=findrad_outofshape(resultshape)
    angle,_,_,_=readfile(pathto,'\\3\\54664_3_Angle.txt', error=False)
    angle1=fitto1024(angle)

    for i in range(0,N,1):
        angle1[:,i]=scipy.ndimage.interpolation.shift(angle1[:,i], +0.5, order=3)
    result000,_,_,_=readfile(pathto,'\\3\\54664_3_Angle_Abelized.dat', error=False)

    #angle1=fitto1024(angle)
    T_dir_cur_rz,_,_,_=readfile(pathto,'\\2\\Tomasz_Current\\54664_2_Field-j_(TOTzr)-DIRECT.dat', error=False)
    T_ret_cur_rz,_,_,_=readfile(pathto,'\\2\\Tomasz_Current\\54664_2_Field-j_(TOTzr)-RETURN.dat', error=False)
    T_curr_tot_rz=(T_dir_cur_rz-T_ret_cur_rz)
    um.show_new_image(np.roll(cut1,125,axis=1),1)
    np.amax(np.roll(cut1,125,axis=0))
    cut1[512:1024,:]=cut1[0:512,:][::-1]
    angle1=cut1
    result=cut1
    np.savetxt(pathto+'Phase.txt', cut1)
  
    print('Input image!')     
 

#,extent=[0,np.amax(xline)/2,np.amin(yline),np.amax(yline)]
    plt.imshow((field*resultshape)[256:1024-256,:512],vmin=-0.5, vmax=0.5, cmap=My_Colormaps.my_inv)
    cbar=plt.colorbar()
    cbar.ax.tick_params(labelsize=22)
    cbar.set_label('MG', labelpad=-55, y=1.06, rotation=0)
    plt.xlabel('z, $\mu$m')
    plt.ylabel('y, $\mu$m')
    plt.tick_params(axis='both', which='major', labelsize=24)
    plt.tick_params(axis='both', which='minor', labelsize=24)
    plt.savefig('K:\\incline1.SVG',dpi=1000,bbox_inches='tight')


    plt.imshow(((cv2.blur(fullcurr,(1,1))))[256:1024-256,:512],extent=[0,512*3.66,-256*3.66,256*3.66],cmap=cm.seismic, vmax=1e13, vmin=-1e13)
    cbar=plt.colorbar()
    cbar.ax.tick_params(labelsize=22)
    cbar.set_label('Current dens', labelpad=-55, y=1.08, rotation=0)
    plt.xlabel('z, $\mu$m')
    plt.ylabel('r, $\mu$m')
    plt.tick_params(axis='both', which='major', labelsize=24)
    plt.tick_params(axis='both', which='minor', labelsize=24)
    plt.savefig('K:\\54664_3_CurrDens.jpg',dpi=500,bbox_inches='tight')

    fig, ax = plt.subplots(5)
    fig.tight_layout()
    ax[0].plot(T_dir_z[:300],color='blue',label='direct') 
    ax[0].plot(-T_inv_z[:300],'red',label='return')
    ax[0].set_title('Tomasz_ONLY_z')

    ax[3].plot(T_dir_rz[:300],color='blue',label='direct') 
    ax[3].plot(-T_inv_rz[:300],'red',label='return')
    ax[3].set_title('Tomasz_TOTzr')

    ax[4].plot(I_tot_dir_zr[:300],'blue',label='direct')
    ax[4].plot(-I_tot_inv_zr[:300],'red',label='return')
    ax[4].set_title('Iurii_TOTzr_Maxwell')

    ax[1].plot(I_tot_dir_z[:300],'blue',label='direct')
    ax[1].plot(-I_tot_inv_z[:300],'red',label='return')
    ax[1].set_title('Iurii_ONLY_z_Maxwell')

    ax[2].plot(totcurdirect[:300],'blue',label='direct')
    ax[2].plot(totcurinver[:300],'red',label='return')
    ax[2].set_title('Iurii_Circulation_theorem')
    ax[0].legend()
    ax[2].legend()
    ax[3].legend()
    ax[1].legend()
    ax[4].legend()
    plt.savefig('K:\\Current_Comparison_Results.jpg',dpi=500,bbox_inches='tight')


    plt.plot(np.arange(500)*3.66,totcurdir[:500],color='blue',label='direct') 
    plt.plot(np.arange(500)*3.66,totcurinv[:500],'red',label='return')
    plt.title('Currents Z for 54664_3')
    plt.xlabel('z, mkm')

    plt.legend()
    plt.savefig('K:\\Currents_Z_546643.jpg',dpi=500,bbox_inches='tight')


    coordinatecut=175
    plt.plot((np.arange(0,600)-300)*3.6, field_aga_nocorr[212:812,coordinatecut], label='Without correction',color='red',linewidth = 2)
    plt.plot((np.arange(0,600)-300)*3.6, field_aga_corr[212:812,coordinatecut],label='With correction', color='blue',linewidth = 2)
    plt.plot((np.arange(0,600)-300)*3.6, 0*np.arange(0,600), color='grey')
    plt.grid()
    plt.legend(loc='upper right', fontsize=30)
    plt.xlabel('r, $\mu$m',fontsize=32)
    plt.tick_params(axis='x', which='major', labelsize=30)
    plt.tick_params(axis='y', which='major', labelsize=26)
    plt.ylabel('B, MG',fontsize=32)

    plt.savefig('K:\\52992_1_cut_noncorr_and_corr_210.pdf',dpi=1000,bbox_inches='tight')

    coordinatecut=120
    plt.plot((np.arange(0,600)-300)*3.6, (field*resultshape)[212:812,coordinatecut], label='Without correction',color='black',linewidth = 2)
    plt.plot((np.arange(0,600)-300)*3.6, 0*np.arange(0,600), color='grey')
    plt.grid()
    #plt.legend(loc='upper right', fontsize=30)
    plt.xlabel('y, $\mu$m',fontsize=32)
    plt.tick_params(axis='x', which='major', labelsize=30)
    plt.tick_params(axis='y', which='major', labelsize=26)
    plt.ylabel('φ, rad',fontsize=32)
    plt.savefig('K:\\{3_Sleft_100_c1.pdf',dpi=1000,bbox_inches='tight')

    plt.plot(np.arange(-100,100),SleftReal1[412:612,100],color='black', label='Reference function',linewidth = 2, zorder=3)
    plt.plot(np.arange(-100,100),SleftNo1[412:612,100],color='red', label='Constant background added to φ',linewidth = 2, zorder=2)
    plt.plot(np.arange(-100,100),SleftExp1[412:612,100],color='blue', label='Background corrected by exponential shift function',linewidth = 3, zorder=1)
    plt.plot(np.arange(-100,100), np.zeros(200),color='grey')
    plt.grid()
    plt.tick_params(axis='both', which='major', labelsize=24)
    plt.tick_params(axis='both', which='minor', labelsize=24)
    plt.xlabel('r, px')
    plt.ylabel('φR/r, rad')
    leg=plt.legend(loc='upper right', fontsize=25)
    leg.get_lines()[0].set_linewidth(4)
    leg.get_lines()[1].set_linewidth(4)
    leg.get_lines()[2].set_linewidth(4)
    plt.savefig('K:\\ExpCorrectionAngleNorm.pdf',dpi=1000,bbox_inches='tight')
    """      
    plt.plot(yline[int(N/2):N:1],image[int(N/2):N:1,1])
    plt.plot(xline,image[256,:])
    """
    
    print('Transformed image!')  
    plt.imshow(np.array(result0).reshape(512,512),cmap=cm.hot)
    plt.colorbar()
    plt.savefig('D://result.png',dpi=300,bbox_inches='tight')
    print('Image saved!')  
    print('------------')  

    field11=field*resultshape
    
    
    plt.plot(angle1[200:824,100], 'black')
    plt.plot(Sleft[200:824,100], 'red')
    plt.plot(Sleft1[200:824,100]/25, 'blue')
    plt.plot(np.arange(624),np.zeros((624,)),color='grey')

    #field11[512:1024]=-field11[512:1024]
    plt.plot(field[512:712,100],'blue')
    plt.plot(-fieldSim[512:812,100]/1e6,'red')
    plt.plot(np.arange(200),np.zeros((200,)),color='grey')
    
    plt.plot(Sleft1[:,100]/25, 'black')
    plt.plot(result000[:,100]/1e21,'magenta')
    plt.plot(np.arange(1024),np.zeros((1024,)),color='grey')
    
    #cut[:,i]=cut[:,i]-cut[512,i]
    cut[513:1024]=cut[1:512][::-1]
    
    for i in range(0,N,1):
        field11[:,i]=scipy.ndimage.interpolation.shift(field11[:,i], -0.5, order=3)

    
    cut[512:1024]=cut[0:512][::-1]
    
    
    gamma1=find_gamma(Bfinal,Breference,30,45)
    initialangle=-1.53589
    angle=(-np.arccos(gamma1*np.cos(initialangle))-initialangle)
    angle1=angle
    
    plt.plot(angle1[:,100],linewidth=3, label='Reconstruction')
    plt.plot(phiSim[:,100],linewidth=3, label='Reference')
    plt.grid()
    plt.xlabel('y, px',fontsize=32)
    plt.tick_params(axis='x', which='major', labelsize=28)
    plt.tick_params(axis='y', which='major', labelsize=28)
    plt.ylabel('φ, rad',fontsize=32)
    leg=plt.legend(fontsize=28)
    leg_lines = leg.get_lines()
    plt.setp(leg_lines, linewidth=6)
    plt.savefig('K:\\angle_with_dif_noise.pdf',dpi=1000,bbox_inches='tight')

    plt.plot(ASim[:,100],linewidth=3, label='Reconstruction')
    #plt.plot(result0[:,100],linewidth=3, label='Reference')
    plt.grid()
    plt.xlabel('y, px',fontsize=32)
    plt.tick_params(axis='x', which='major', labelsize=28)
    plt.tick_params(axis='y', which='major', labelsize=28)
    plt.ylabel('$n_e, cm^{-3}$',fontsize=32)
   # leg=plt.legend(fontsize=28)
    leg_lines = leg.get_lines()
    plt.setp(leg_lines, linewidth=6)
    plt.savefig('K:\\no_noise_density.pdf',dpi=1000,bbox_inches='tight')
    
    plt.plot(cv2.blur(field,(3,3))[:,100],linewidth=2, label='Reconstruction')
    plt.plot(fieldSim[:,100]/1e6,linewidth=2, label='Reference')
    plt.grid()
    plt.xlabel('y, px',fontsize=32)
    plt.tick_params(axis='x', which='major', labelsize=28)
    plt.tick_params(axis='y', which='major', labelsize=28)
    plt.ylabel('B, MG',fontsize=32)
    leg=plt.legend(fontsize=28)
    leg_lines = leg.get_lines()
    plt.setp(leg_lines, linewidth=6)
    plt.savefig('K:\\twice_bigger_field.pdf',dpi=1000,bbox_inches='tight')
    
    
    plt.plot(cv2.blur(field,(3,3))[412:612,100],linewidth=3, label='Reconstruction')
    plt.plot(fieldSim[412:612,100]/1e6,linewidth=3, label='Reference')
    plt.grid()
    plt.xlabel('y, px',fontsize=32)
    plt.tick_params(axis='x', which='major', labelsize=28)
    plt.tick_params(axis='y', which='major', labelsize=28)
    plt.ylabel('B, MG',fontsize=32)
    leg=plt.legend(fontsize=28)
    leg_lines = leg.get_lines()
    plt.setp(leg_lines, linewidth=6)
    plt.savefig('K:\\2percent_field_close.pdf',dpi=1000,bbox_inches='tight')

    plt.imshow(field11[256:1024-256,10:512], vmin=-0.5, vmax=0.5, cmap=My_Colormaps.my_inv)
    cbar=plt.colorbar()
    cbar.ax.tick_params(labelsize=24)
    cbar.set_label('MG', labelpad=-80, y=1.06, rotation=0)
    plt.xlabel('z, px',fontsize=30)
    plt.ylabel('y, px',fontsize=30)
    plt.tick_params(axis='both', which='major', labelsize=26)
    plt.tick_params(axis='both', which='minor', labelsize=26)
    plt.savefig('K:\\2percent_fieldAll.pdf',dpi=1000,bbox_inches='tight')
    
    
    plt.plot(np.log(np.abs(fftimg_shot_out[511,:])),label='Simulated')     
    plt.plot(np.log(np.abs(fftimg2[511,:])),label='Real')
    plt.grid()
    plt.xlabel('y, px',fontsize=32)
    plt.tick_params(axis='x', which='major', labelsize=28)
    plt.tick_params(axis='y', which='major', labelsize=28)
    plt.ylabel('Log(Spectrum), a.u.',fontsize=32)
    leg=plt.legend(fontsize=28)
    leg_lines = leg.get_lines()
    plt.setp(leg_lines, linewidth=6)
    plt.savefig('K:\\spectrum_slice1.pdf',dpi=1000,bbox_inches='tight')

    plt.plot(np.log(np.abs((addnoise*fftimg1ref/10000+fftimg1ref)[510,:])),label='Simulated')     
    plt.plot(np.log(np.abs((fftimg2)[510,:])),label='Real')
    plt.grid()
    plt.xlabel('y, px',fontsize=32)
    plt.tick_params(axis='x', which='major', labelsize=28)
    plt.tick_params(axis='y', which='major', labelsize=28)
    plt.ylabel('Log(Spectrum), a.u.',fontsize=32)
    leg=plt.legend(fontsize=28)
    leg_lines = leg.get_lines()
    plt.setp(leg_lines, linewidth=6)
    plt.savefig('K:\\spectrum_sim_slice1.pdf',dpi=1000,bbox_inches='tight')

    return()

def correction(angle1,Phase):
    Nmiddle=512
    Phase=cv2.blur(Phase,(11,11))
    Sleft=np.zeros_like(angle1)
    for qwe in range (0,1024,1):
        Sleft[:,qwe]=angle1[:,qwe]-angle1[Nmiddle,qwe]*(Phase[:,qwe]/(Phase[Nmiddle,qwe]))**2
    return(Sleft)
'''
um.show_new_image(SleftCorr*(SleftCorr>-0.02)*(SleftCorr<0.02),1)
um.show_new_image(angle1*(angle1>-0.02)*(angle1<0.02),1)
um.show_new_image(D*(D<0.1),1)


    plt.imshow(SleftCorr[:,:],cmap=My_Colormaps.my_inv, vmax=0.02, vmin=-0.02)
    cbar=plt.colorbar()

    plt.imshow(angle1[:,:],cmap=My_Colormaps.my_inv, vmax=0.02, vmin=-0.02)
    cbar=plt.colorbar()

    plt.imshow(D[:,:],cmap=My_Colormaps.my_inv, vmax=0.1, vmin=0)
    cbar=plt.colorbar()

#=========================================================
#=========================================================
#=========================================================
#=========================================================
#=========================================================
#=========================================================
#=========================================================
#=========================================================
'''
def angle_back(result01,field11):
    ASim=result01
    a,b=np.shape(ASim)
    fieldSim=field11*1e6 #Gs
    onepix=(3.6e-4) #cm
    summa=0
    phiSim=np.zeros_like(ASim)
    import scipy

    for ii in range(0,512,1):
        print(ii)
    #for kkk in range(1,512,1):
     #   if resultradcont[kkk,ii]==1:
     #       Nmin1=kkk
     #       break         
    #RRR=512-Nmin1 
    #print(RRR)
        for i in range (512,1024,1): #512+RRR
            for r in range(i,1024,1):
                try:
                    summa=summa+fieldSim[r,ii]*ASim[r,ii]*((i-512)*onepix)*sqrt(1/(((r-512)*onepix)**2-((i-512)*onepix)**2))*onepix
                except:
                    pass
                phiSim[i,ii]=5.24*10**(-17)*((808*10**(-7))**2)*(summa)
                summa=0     
    phiSim[512:1024,:]=-phiSim[512:1024,:]
    phiSim[1:513,:]=phiSim[512:1024,:][::-1]
    phiSim=-phiSim
    um.show_new_image(phiSim,1)
    um.show_new_image(angle1,1)

    plt.imshow(phiSim,cmap=My_Colormaps.my_inv,extent=[0,np.amax(xline),np.amin(yline),np.amax(yline)])
    plt.colorbar()
#plt.savefig('K:\\Work\\PALS\\TEST\\test512_005.png',dpi=300,bbox_inches='tight') 
    plt.show()
    plt.close()
    return(phiSim)
   
import abel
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


def reverse():
    
    f_phi_bigR=np.zeros((1024,))
    for i in range(341,683):
        f_phi_bigR[i]=fieldSim[i,50]*(808e-7)*ASim[i,50]/(1.7e3*(512-i)/512)
        
    f_phi_bigR1=f_phi_bigR*1e-14*4.46*(808e-7)*(512*3.66e-4)
    #f_phi_bigR1=ASim[:,50]*1e-14*4.46*(808e-7)#/(172*3.66e-4) #
    summa=0
    onepix=3.66e-4
    anglenay=np.zeros_like(f_phi_bigR1)
    ii=100
    print(ii)
    for i in range (0,1024,1):
        for r in range(i,1024,1):
            try:
                summa=summa+2*f_phi_bigR1[r]*((r-512)*onepix)*sqrt(1/(((r-512)*onepix)**2-((i-512)*onepix)**2))*onepix
            except:
                pass
        anglenay[i]=(summa)
        summa=0        
    anglenay[1:513]=anglenay[512:1024][::-1]
    
    
    anglenay1=abel.hansenlaw.hansenlaw_transform(f_phi_bigR1[512:], direction='forward',dr=3.66e-4,hold_order=0)
    
    plt.plot(anglenay, label='back-calculated from field')
    plt.plot(deltaSim[:,50], label='reference')
    plt.legend()
'''




um.show_new_image(ASim,1)
um.show_new_image(angle1,1)
um.show_new_image(field1,1)

plt.plot(np.arange(-np.amax(xline)/2,np.amax(xline)/2,np.amax(xline)/1024),phiSim[:,100],'b')
plt.plot(np.arange(-np.amax(xline)/2,np.amax(xline)/2,np.amax(xline)/1024),angle1[:,100],'r')


#plt.plot(field[:,100],'r')
plt.plot(field1[:,150])

def synt_int_creat(phiSim, deltaSim)
initialangle=-1.53589

gammaSim=((np.cos(phiSim+initialangle))) #not real gamma, real gamma=gamma1/gamma2
gammanofieldSim=np.ones_like(gammaSim)*(np.cos(initialangle))
NUx=0
NUy=0.08 #пиков в сек      
Bref=(np.ones_like(deltaSim)*1e5)*gammanofieldSim
Bprobe=(np.ones_like(deltaSim)*1e5)*gammanofieldSim
Breference=np.zeros_like(ASim)

for i in range(1,a,1):
    for j in range (1,b,1):
        ishifted=i-a/2
        jshifted=j
        Breference[i,j]=Bprobe[i,j]**2 + Bref[i,j]**2 + 2*Bprobe[i,j]*Bref[i,j]*cos(2*pi*(NUx*ishifted+NUy*jshifted))
        
BreferenceIm= Image.fromarray(Breference)
BreferenceIm.save('K:\\Ref_Field_from_int_Aga.tif')



Bref=(np.ones_like(deltaSim)*1e5)*gammanofieldSim
Bprobe=(np.ones_like(deltaSim)*1e5)*gammaSim
gammacompare=Bprobe/Bref

Bfinal=np.zeros_like(deltaSim)
for i in range(1,a,1):
    for j in range (1,b,1):
        ishifted=i-a/2
        jshifted=j
        Bfinal[i,j]=Bprobe[i,j]**2 + Bref[i,j]**2 + 2*Bprobe[i,j]*Bref[i,j]*cos(2*pi*(NUx*ishifted+NUy*jshifted)-deltaSim[i,j]*2*pi)#+0.1*np.amax(Bprobe[i,j])
BfinalIm= Image.fromarray(Bfinal)
BfinalIm.save('K:\\Field_from_int_Aga.tif')

tmpmin=0
for i in range(100,200,1):
    tmpmin1=abs(1-abs(np.amax(phiSim[200:800,i])/np.amax(angle1[200:800,i])))
    print(tmpmin1)
    if tmpmin1>tmpmin:
        tmpmin=tmpmin1
 
qwe=50  
zero=0
Axis=list()
for qwe in range(40,140,1):
    for i in range (500,524,1):
        if angle[i,qwe]>0 and angle[i+1,qwe]<0:
            zero=i+0.5
            break
    Axis.append(zero)
    print(zero)    
 #----------------------------------------------

gamma1=find_gamma(image,imageref,20,20)
initialangle=-1.53589
angle=(-np.arccos(gamma1*np.cos(initialangle))-initialangle)
angle1=angle
   
qwe=50  
zero=0
Aaa0=list()
for qwe in range(0,512,1):
    #Aaa0.append(100*angle[512,qwe]/np.amax(phiSim[:,qwe]))
    Aaa0.append(angle[512,qwe])

plt.plot(Aaa0)


gamma1=find_gamma(image,imageref,50,50)
initialangle=-1.53589
angle=(-np.arccos(gamma1*np.cos(initialangle))-initialangle)
angle1=angle
    
qwe=50  
zero=0
Aaa=list()
for qwe in range(0,512,1):
    #Aaa.append(100*angle[512,qwe]/np.amax(phiSim[:,qwe]))
    Aaa.append(angle[512,qwe])


gamma1=find_gamma(image,imageref,100,100)
initialangle=-1.53589
angle=(-np.arccos(gamma1*np.cos(initialangle))-initialangle)
angle1=angle
    
qwe=50  
zero=0
Aaa1=list()
aaaa=list()
for qwe in range(0,512,1):
    #Aaa1.append(100*angle[512,qwe]/np.amax(phiSim[:,qwe]))
    Aaa1.append(angle[512,qwe])
    aaaa.append(np.amax(angle[:,qwe]))

plt.plot(Aaa0)    
plt.plot(Aaa)   
plt.plot(Aaa1)
plt.plot(aaaa,color ='black',linestyle ='--') #c8c8c8
plt.plot(np.arange(1,512)*0,color ='black')   

plt.xlabel('Coordinate z along angle anti-symmetry axis, px')
#plt.ylabel('Deviation from zero, %')
plt.ylabel('Angle, rad')



from scipy.interpolate import make_interp_spline, BSpline

# 300 represents number of points to make between T.min and T.max

spl = make_interp_spline(T, power, k=3)  # type: BSpline
power_smooth = spl(xnew)

plt.plot(xnew, power_smooth)
plt.show()





ASim1=result0
a,b=np.shape(ASim)

deltaSim1=D
fieldSim1=field1*1e6
onepix=(3.6e-4) #cm
summa=0
import scipy
for i in range(0,1024,1):
    ASim1[:,i]=scipy.ndimage.interpolation.shift(ASim1[:,i], 0.5, order=3)
    fieldSim1[:,i]=scipy.ndimage.interpolation.shift(fieldSim1[:,i], 0.5, order=3)

phiSim1=np.zeros_like(ASim)
for ii in range(0,512,1):
    print(ii)
    #for kkk in range(1,512,1):
     #   if resultradcont[kkk,ii]==1:
     #       Nmin1=kkk
     #       break         
    #RRR=512-Nmin1 
    #print(RRR)
    for i in range (512,1024,1): #512+RRR
        for r in range(i,1024,1):
            try:
                summa=summa+fieldSim1[r,ii]*ASim1[r,ii]*((i-512)*onepix)*sqrt(1/(((r-512)*onepix)**2-((i-512)*onepix)**2))*onepix
            except:
                pass
        phiSim1[i,ii]=5.24*10**(-17)*((808*10**(-7))**2)*(summa)
        summa=0     
phiSim1[512:1024,:]=-phiSim1[512:1024,:]
phiSim1[1:513,:]=phiSim1[512:1024,:][::-1]
phiSim1=-phiSim1
um.show_new_image(phiSim1,1)

field=np.loadtxt(pathto+'\\result0.dat', unpack=True)

plt.imshow(field_nc_case1[:,:]*(A>0.1),cmap=My_Colormaps.my_inv,extent=[0,np.amax(xline),np.amin(yline),np.amax(yline)],vmax=3,vmin=0)
cbar=plt.colorbar()
plt.savefig(pathto+'field_nc_case1_-3_0.png',dpi=300,bbox_inches='tight')


field_c_case1
field_nc_case1
'''