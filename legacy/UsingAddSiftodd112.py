# -*- coding: utf-8 -*-
"""
Created on Sun Nov  1 21:50:37 2020

@author: Юрий
"""
#%matplotlib inline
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
import Post_IDEA as PI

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


########### COLOR MAP FOR LOG ###################
#cm1 = LinearSegmentedColormap.from_list("MyCmapName",['purple', "b","green",'yellow', 'orange'],  N=50)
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
 [58640, -99, 587, 2000, '2', '2', '2', 2022]
 ])

path_to_all_folders=pathto='K:\\Work\\PALS\\Vlachos_experimental_images\\interf\\'
#path_to_all_folders = 'K:/Work/PALS/52991/'
#'K:\\Work\\PALS\\Al\\'

##### shot_number, frame_number, angle, delay #########
for shot_number in ('58640',):
    for dens_limit in (1e16, 5e16, 5e17, 5e18, 1e19):
           
        if shot_number == '58635':
            SHIFTING=-25
        elif shot_number =='58640' :
            SHIFTING=-45
            
        frame_number='2'
        Angle_switch='define' #'pre-defined' or 'define' 
        Angle_value_switch='neg' # pos or neg
        After_abel_switch='neg' # pos or neg
        Log_switch='Log' # Log or Lin  #WARNING LOG ONLY IF POSITIVE ABEL
        if Log_switch=='Log':
            used_colormap=newcm1
        else:
            used_colormap=cm.seismic
        Phase_is_present='Yes'
        part='Low' #Up or Low
        
        table_shot_number=np.where(TABLE_SHOTS==shot_number)[0][0]
        pathto=path_to_all_folders+(shot_number)+f'_{dens_limit}\\'+(frame_number)+'\\'
        shot=(shot_number)+'_'+(frame_number)
        
        image,imageref=MF.GetPolarImages(pathto,shot)
        
        
        
        if int(TABLE_SHOTS[table_shot_number,7])==2018:
            d12=430
            d23=385
        if int(TABLE_SHOTS[table_shot_number,7])==2019:
            d12=280   #ps #2019
            d23=430  #ps  #2019
        if int(TABLE_SHOTS[table_shot_number,7])==2022:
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
        
        #z_axis_limit=1200
        y_r_axis_limit=1200
        
        
        try:
            os.mkdir(pathto+'Tomasz_Current\\')
        except:
            print('already exist')
        
        if Angle_switch=='pre-defined':
            '''
            try: 
                angle=np.loadtxt((pathto+shot+'Angle.txt'))
            except:
                print('3 rays')
                pass
            '''
        
            try:
                angle,_,_,_=A1.readfile(pathto,shot+'_Angle_Modified.dat', error=False)
            except:
                angle,_,_,_=A1.readfile(pathto,shot+'Angle.txt', error=False)
        
                                 
            angle1,coeffy,coeffz=A1.stretch_1024(angle)
            #angle1=-angle1
        #angle1=angle ## 1023 case only
        
        if Angle_switch=='define':
            gamma1=MF.find_gamma(image,imageref,100,40)
        
            #initialangle=-(pi/2 + int(init_angle)*(pi)/180)
            initialangle=pi/2+int(init_angle)*(pi)/180
            #angle=(-np.arccos(gamma1*np.cos(initialangle))-initialangle)
            angle=+np.arccos(gamma1*np.cos(initialangle))-initialangle
            angle1,coeffy,coeffz=A1.stretch_1024(angle)
            
            angle1 = np.roll(angle1, SHIFTING, axis=0)
        
            angle1[1:513,:]=angle1[512:,:][::-1]
            #angle1[1:513,:]=angle1[512:,:][::-1]
            #angle1[512:,:]=-angle1[512:,:]
            if Angle_value_switch=='pos':
                angle1=angle1*(angle1>0)
            for i in range(0,np.shape(angle1)[0],1):
                for j in range(0,np.shape(angle1)[1],1):
                    if math.isfinite(angle1[i,j])==False:   
                        angle1[i,j]=0
            angle1=-angle1
        #angle=np.loadtxt(pathto+shot+'_Angle.dat')
        #angle1=A1.fitto1024_new(angle,mode='0')
        
        
        #angle1=check_axis(angle1, 511.5, 512) #CHECK AXIS AND SHIFT TO 511-512
        #angle1[:,:50]=0
        
        
        #phase,_,_,_=A1.readfile(pathto,shot+'_Phase.dat', error=False, t_shape=np.shape(angle))
        phase=np.loadtxt(pathto+'Phase.txt')
        N, M = np.shape(phase)
        _,xx,yy,zz=A1.readfile(pathto,'xxyy.dat', error=False, t_shape=np.shape(angle))
        #density=np.loadtxt(pathto+'result0.dat')
        
        onepix = 3.66
        xx = xx/np.amax(xx)
        yy = yy/np.amax(yy)
        yy = 1e6 * yy * (N * onepix)/2
        xx = 1e6 *xx * M * onepix 
        
        phase,y_coeff,x_coeff=A1.stretch_1024(phase)
        py = onepix / y_coeff
        px = onepix / x_coeff
        
        #A=np.fliplr(A)
        
        xx=xx/1e6
        yy=yy/1e6
        
        phase=np.roll(phase,SHIFTING,axis=0)
        um.save_image(phase,pathto+'PhaseNoSym.png')
        um.show_new_image(phase,1)
        
        #DEFINE AREA 
        phase=phase-np.mean(phase[0:200,200:600])
        if np.mean(phase[200:412,0:200])<-1:
            phase=-phase
        
        phase=phase*(phase>0)
        phase=(cv2.blur(phase,(10,10)))
        phase=(cv2.blur(phase,(10,10)))
        
        
        PredefinedAxis=512
        
        phase[PredefinedAxis-min(PredefinedAxis,np.shape(phase)[0]-PredefinedAxis):PredefinedAxis]=phase[PredefinedAxis:PredefinedAxis+min(PredefinedAxis,np.shape(phase)[0]-PredefinedAxis)][::-1]
        #phase[PredefinedAxis:PredefinedAxis+min(PredefinedAxis,np.shape(phase)[0]-PredefinedAxis)]=phase[PredefinedAxis-min(PredefinedAxis,np.shape(phase)[0]-PredefinedAxis):PredefinedAxis][::-1]
        
        um.show_new_image(phase,1)
        if phase[511,100]==phase[512,100]:
            for i in range(0,1024,1):
                phase[:,i]=scipy.ndimage.interpolation.shift(phase[:,i], 0.5, order=3)
        
        
        #A=np.roll(A,10,axis=0)
        
        
        width,height=np.shape(phase)
        
        
        B=np.copy(phase)
        
        um.save_image(B,pathto+'PhaseMirrAF1.png')
        #np.savetxt(pathto+'PhaseMirrAF1.dat', B)
        
        N,M=np.shape(B)
        
        result0,resultphase,resultrad,resultshape=PI.calculus_abel_vlac(phase,512,'BORDER',N,M,2,700,20, py)
        
        
        
        
        
        #density,xx,yy,zz=A1.readfile(pathto,shot+'_DM.dat', error=False, t_shape=np.shape(angle))
        result01=A1.fitto1024_new(result0,mode='0')
        result01 = result01*(result01>0)
        result01[:, :50]=0
        result01=check_axis(result01, 511.5,511.5) #CHECK AXIS AND SHIFT TO 511-512
        
        #np.savetxt(pathto+'Density_processed.dat', result01)
        
        '''phase_sim=np.zeros_like(phase)
        if Phase_is_present=='No':
            import abel
            for i in range (0,512):
                AbeltransH = 4.49*10**(-14)*((808*10**(-7)))*abel.hansenlaw.hansenlaw_transform(density[512:,i], direction='forward',dr=abs(yy[1]-yy[1025])*1e-6 * 100,hold_order=0)
                phase_sim[512:,i]=AbeltransH
                phase_sim[:512,i]=AbeltransH[::-1]
            phase=phase_sim'''
        ################## SOMETIMES WE NEED TO CALCULATE PHASE FROM DENSITY
        
        
        
        
        
        ##################
        angle1=-angle1
        
        resultshape=result01>dens_limit
        #resultshape_smaller=result01>2e18
        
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
        
        
        #Spart1[int(N/2)-15:int(N/2)+1+15,:]=cv2.blur(Spart1[int(N/2)-15:int(N/2)+1+15,:],(9,9))
        #Spart1[:,:]=cv2.blur(Spart1[:,:],(3,3))
        '''
        for i in range(0,N,1):
            Spart1[:,i]=scipy.ndimage.interpolation.shift(Spart1[:,i], -0.5, order=3)
            Spart[:,i]=scipy.ndimage.interpolation.shift(Spart[:,i], -0.5, order=3)
        '''
        #A1.save(xx,yy,zz, Spart, pathto, shot+'_Angle_Modified.dat')
        #A1.save(xx,yy,zz, Spart1, pathto, shot+'_Angle_Normalized.dat')
        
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
        
        
        density = result01.copy()
        density_copy=np.copy(density)
        for i in range (0,np.shape(density_copy)[0]):
            for j in range (0,np.shape(density_copy)[1]):
                if (density_copy[i,j]<dens_limit):
                    density_copy[i,j]='nan'
        
        
        
            
        f = plt.figure()
        if Log_switch=='Lin':
            dens_max=3e19
            dens_min=dens_limit
            norm = None
        if Log_switch=='Log':
            norm = colors.LogNorm(1e16, )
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
            cbar.set_ticks([1e16, 1e17, 1e18, 3e18, 1e19, 3e19, tick_max])
            cbar.set_ticklabels(["1e16", "1e17", "1e18", "3e18", "1e19", "3e19", str(tick_max).replace('e+', 'e')])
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
        '''
        Abel_Soft='K:\\Work\\PALS\\AgnieszkaSoftware\\AbelFFTTCodd\\'
         
        Spart1023=np.zeros_like(Spart1)
        for i in range (0,1024):
            Spart1023[:,i]=scipy.ndimage.interpolation.shift(Spart1[:,i], -0.5, order=3)
        Spart1023=Spart1023[:-1,:]
        
        A1.save(xx,yy,zz, Spart1023, Abel_Soft, shot+'_Angle_Normalized.dat')
        
        ########### TAKE CARE POS OR NEG #########
        with open(Abel_Soft+'AbelFFTTCodd.bat','w') as f:
            f.write('cd '+Abel_Soft+ '\n'+
                    'START /WAIT '+'AbelFFTTCodd.exe '+shot+'_Angle_Normalized.dat '+shot+'_Angle_Abelized.dat '+ str(int(-yy[0]+yy[-1]))+' '+str(int(np.amax(xx)))+' 808')
            f.close()
        run_batch_file(Abel_Soft+'AbelFFTTCodd.bat')
        
        shutil.copy2(Abel_Soft+shot+'_Angle_Abelized.dat', pathto+shot+'_Angle_Abelized.dat')
        result000_like_dens,_,_,_=A1.readfile(pathto,shot+'_Angle_Abelized.dat', error=False)
        '''
        #import Post_IDEA as PI
        #result000,result000_like_dens=PI.calculus_abel_magnetic1(cv2.blur(Sleft1,(1,1)),1024,1024,2,1024,0,resultradcont,py=3.6, ignoreborder=False)
        result000,result000_like_dens=PI.calculus_abel_magnetic1(Sleft1,1024,1024,1,1024,0, resultradcont, py, ignoreborder=False)
        
        #result000_like_dens=cv2.blur(result000_like_dens,(10,10))
        '''
        for i in range(0,1024,1):
            field11[:,i]=scipy.ndimage.interpolation.shift(field11[:,i], 0.5, order=3)
            result01[:,i]=scipy.ndimage.interpolation.shift(result01[:,i], 0.5, order=3)
        '''
        
        for i in np.arange(M):
            for j in np.arange(N):
                if not resultshape[j-1,i] and resultshape[j,i] :
                    print(j)
                    resultshape[j-1,i] = True
                    break
                
        resultradcont=A1.findrad_outofshape(resultshape)
        
        
        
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
        
        
        '''
        f = plt.figure()
        ax=f.add_subplot(111)
        if Log_switch=='Log':
            norm = colors.SymLogNorm(0.01, )
            max_order=len(str(int(np.amax(field11))))-1
            tick_max=int((np.floor(np.amax(field11)/10**(max_order)))*10**(max_order))
            if tick_max==0.01 or tick_max==0.03 or tick_max==0.1  or tick_max==0.3 or tick_max==1 or tick_max==3:
                tick_max=1e5*tick_max
            #field11=field11*(field11>0)
            field_max=tick_max
            field_min=-tick_max    
        if Log_switch=='Lin':
            norm=None
            field_max=2
            field_min=-2
        plt.imshow((field11)[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=cm2, vmax=field_max, vmin=field_min, norm=norm)
        cbar = plt.colorbar()
        if Log_switch=='Log':
            cbar.set_ticks([-tick_max, -1, -0.1, -0.01, 0, 0.01, 0.1,  1, tick_max])
            cbar.set_ticklabels(["-"+str(tick_max), "-1","-0.1", "-0.01", "0", "0.01", '0.1', '1', str(tick_max)])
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
        plt.savefig(pathto+shot+'_Field_noncorr_symlog.pdf',dpi=500,bbox_inches='tight')
        plt.close()
        '''
        '''
        for i in range(0,1024,1):
            field11[:,i]=scipy.ndimage.interpolation.shift(field11[:,i], -0.5, order=3)'''
        #A1.save(xx,yy,zz, field11, pathto, shot+'_Field.dat')
        
        circz,circrad,fullcurr=MF.curDens_virt(-field11,resultradcont, pixel_size_r=abs(yy[1]-yy[1025])*1e-6, pixel_size_z=abs(xx[1]-xx[2])*1e-6 ) #minus because B_phi is negative
        #  this was current! Meaning the positive charge direction
        #  multiply by -1 to take the ELECTRONS MOVING
        circz=-circz
        circrad=-circrad
        
        
        mask = result01.copy()
        mask = mask * 1.6e-19 * 3e10 * 1e4
        
        resultshape_smaller=resultshape#result01>dens_limit
        #circz = circz*resultshape_smaller
        #circrad = circrad*resultshape_smaller
        #fullcurr = fullcurr*resultshape_smaller
        
        #circz = circz*(np.abs(circz)<mask)
        #circrad = circrad*(np.abs(circrad)<mask)
        #fullcurr = fullcurr*(np.abs(fullcurr)<mask)
        
        
        totcurdir_z,totcurinv_z=MF.integrate_current(circz, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=False)
        #totcurdir_rz,totcurinv_rz=MF.integrate_current(fullcurr, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=False)
        totcurdir_r,totcurinv_r=MF.integrate_current_R(circrad, pixel_size_r=abs(yy[1]-yy[1025])*1e-6, pixel_size_z=abs(xx[1]-xx[2])*1e-6,diameter=False)
        #totcurdir_r1,totcurinv_r1=MF.integrate_current(circrad, pixel_size=abs(yy[1]-yy[1025])*1e-6,diameter=False)
        
        
        
        '''
        f = plt.figure() 
        ax=f.add_subplot(111)
        plt.imshow(((cv2.blur(circz,(1,1))))[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=cm.seismic, vmax=1e14, vmin=-1e14)
        cbar=plt.colorbar()
        cbar.ax.tick_params(labelsize=22)
        cbar.set_label(r'j$_{rz}$ [A/m$^2]$', labelpad=-55, y=1.09, rotation=0, fontweight='bold')
        plt.xlabel('z [$\mu$m]')
        plt.ylabel('r [$\mu$m]')
        plt.tick_params(axis='both', which='major', labelsize=20)
        plt.tick_params(axis='both', which='minor', labelsize=20)
        for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
            ax.spines[side].set_linewidth(2)
        plt.xticks(np.arange(min(xx), max(xx)+1, 500))
        plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 250))
        plt.title('Current density Z', fontsize=22 )
        axes = plt.gca()
        axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
        axes.set_xlim([0,z_axis_limit])
        plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
        plt.savefig(pathto+shot+'_CurrDens_Z.jpg',dpi=500,bbox_inches='tight')
        bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
        width, height = bbox.width, bbox.height
        plt.close()
        
        f = plt.figure()
        ax=f.add_subplot(111)
        plt.imshow(((cv2.blur(circrad,(1,1))))[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=cm.seismic, vmax=1e14, vmin=-1e14)
        cbar=plt.colorbar()
        cbar.ax.tick_params(labelsize=22)
        cbar.set_label(r'j$_{rz}$ [A/m$^2]$', labelpad=-55, y=1.09, rotation=0, fontweight='bold')
        plt.xlabel('z [$\mu$m]')
        plt.ylabel('r [$\mu$m]')
        plt.tick_params(axis='both', which='major', labelsize=20)
        plt.tick_params(axis='both', which='minor', labelsize=20)
        for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
            ax.spines[side].set_linewidth(2)
        plt.xticks(np.arange(min(xx), max(xx)+1, 500))
        plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 250))
        plt.title('Current density R', fontsize=22 )
        axes = plt.gca()
        axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
        axes.set_xlim([0,z_axis_limit])
        plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
        plt.savefig(pathto+shot+'_CurrDens_R.jpg',dpi=500,bbox_inches='tight')
        bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
        width, height = bbox.width, bbox.height
        plt.close()
        
        f = plt.figure()
        ax=f.add_subplot(111)
        plt.imshow(((cv2.blur(fullcurr,(1,1))))[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=cm.seismic, vmax=1e14, vmin=-1e14)
        cbar=plt.colorbar()
        cbar.ax.tick_params(labelsize=22)
        cbar.set_label(r'j$_{rz}$ [A/m$^2]$', labelpad=-55, y=1.09, rotation=0, fontweight='bold')
        plt.xlabel('z [$\mu$m]')
        plt.ylabel('r [$\mu$m]')
        plt.tick_params(axis='both', which='major', labelsize=20)
        plt.tick_params(axis='both', which='minor', labelsize=20)
        for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
            ax.spines[side].set_linewidth(2)
        plt.xticks(np.arange(min(xx), max(xx)+1, 500))
        plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 250))
        plt.title('Current density RZ', fontsize=22 )
        axes = plt.gca()
        axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
        axes.set_xlim([0,z_axis_limit])
        plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
        plt.savefig(pathto+shot+'_CurrDens_RZ.jpg',dpi=500,bbox_inches='tight')
        bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
        width, height = bbox.width, bbox.height
        plt.close()
        '''
        
        ####################### CURRENTS IN LOG
        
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
            curr_max=1e14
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
        plt.savefig(pathto+shot+'_CurrDens_Z_Direct14.jpg',dpi=500,bbox_inches='tight')
        bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
        width, height = bbox.width, bbox.height
        plt.close()
        
        '''f = plt.figure() 
        if Log_switch=='Log':
            norm = colors.SymLogNorm(1e9, )
            max_order=len(str(int(np.amax(circz))))-1
            tick_max=(np.floor(np.amax(circz)/10**(max_order)))*10**(max_order)
            if tick_max==1e9 or tick_max==1e10 or tick_max==1e11  or tick_max==1e12 or tick_max==1e13:
                tick_max=1e5*tick_max
            curr_max=1000*tick_max
            curr_min=-1000*tick_max    
        if Log_switch=='Lin':
            norm=None
            curr_max=1e13
            curr_min=0
        ax=f.add_subplot(111)
        plt.imshow(((cv2.blur(circz,(1,1))))[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=used_colormap, norm=norm, vmax=curr_max, vmin=curr_min)
        cbar=plt.colorbar()
        cbar.ax.tick_params(labelsize=22)
        cbar.set_label(r'j$_{z}$ [A/m$^2]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
        plt.xlabel('z [$\mu$m]')
        plt.ylabel('r [$\mu$m]')
        plt.tick_params(axis='both', which='major', labelsize=20)
        plt.tick_params(axis='both', which='minor', labelsize=20)
        if Log_switch=='Log':
            cbar.set_ticks([1e9,-1e9, 1e10,-1e10, 1e11,-1e11, 1e12,-1e12, 1e13,-1e13, tick_max, -tick_max])
            cbar.set_ticklabels(["1e9","-1e9",'1e10', '-1e10','1e11','-1e11','1e12', '-1e12', '1e13','-1e13', "{:.0e}".format(tick_max).replace('e+', 'e'), '-'+"{:.0e}".format(tick_max).replace('e+', 'e')])
        for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
            ax.spines[side].set_linewidth(2)
        plt.xticks(np.arange(min(xx), max(xx)+1, 500))
        plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 250))
        plt.title('Direct current density Z', fontsize=22, y=1.08, pad=14 )
        axes = plt.gca()
        axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
        axes.set_xlim([0,z_axis_limit])
        plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
        plt.savefig(pathto+shot+'_CurrDens_Z_Direct_log.jpg',dpi=500,bbox_inches='tight')
        bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
        width, height = bbox.width, bbox.height
        plt.close()'''
        
        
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
            curr_max=5e13
            curr_min=-5e13
        ax=f.add_subplot(111)
        plt.imshow(((cv2.blur(circz,(1,1)))*resultshape_smaller)[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=used_colormap, norm=norm, vmax=curr_max, vmin=curr_min)
        cbar=plt.colorbar()
        cbar.ax.tick_params(labelsize=22)
        cbar.set_label(r'j$_{z}$ [A/m$^2]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
        plt.xlabel('z [$\mu$m]')
        plt.ylabel('r [$\mu$m]')
        plt.tick_params(axis='both', which='major', labelsize=20)
        plt.tick_params(axis='both', which='minor', labelsize=20)
        if Log_switch=='Log':
            cbar.set_ticks([1e9, 1e10, 1e11, 1e12, 1e13, tick_max])
            cbar.set_ticklabels(["1e9",'1e10', '1e11','1e12', '1e13', "{:.0e}".format(tick_max).replace('e+', 'e')])
        for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
            ax.spines[side].set_linewidth(2)
        plt.xticks(np.arange(min(xx), max(xx)+1, 250))
        plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 200))
        plt.title('Direct current density Z', fontsize=22, y=1.08, pad=14 )
        axes = plt.gca()
        axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
        axes.set_xlim([0,z_axis_limit])
        plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
        plt.savefig(pathto+shot+'_CurrDens_Z_Direct_5e13.pdf',dpi=500,bbox_inches='tight')
        bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
        width, height = bbox.width, bbox.height
        plt.close()
        '''
        circz1=np.copy(circz)
        for i in range(0,1024):
            for j in range(0,1024):
                if circz1[i,j]<1e9 and circz1[i,j]>-1e9:
                    circz1[i,j]=None
        f = plt.figure() 
        if Log_switch=='Log':
            norm = colors.SymLogNorm(1e9, )
            max_order=len(str(int(np.amax(circz))))-1
            tick_max=(np.floor(np.amax(circz)/10**(max_order)))*10**(max_order)
            if tick_max==1e9 or tick_max==1e10 or tick_max==1e11  or tick_max==1e12 or tick_max==1e13:
                tick_max=1e5*tick_max
            curr_max=tick_max
            curr_min=-tick_max    
        if Log_switch=='Lin':
            norm=None
            curr_max=5e13
            curr_min=-5e13
        ax=f.add_subplot(111)
        plt.imshow(((cv2.blur(circz,(1,1)))*resultshape_smaller)[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=cm1, norm=norm, vmax=curr_max, vmin=curr_min)
        cbar=plt.colorbar()
        cbar.ax.tick_params(labelsize=22)
        cbar.set_label(r'j$_{z}$ [A/m$^2]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
        plt.xlabel('z [$\mu$m]')
        plt.ylabel('r [$\mu$m]')
        plt.tick_params(axis='both', which='major', labelsize=20)
        plt.tick_params(axis='both', which='minor', labelsize=20)
        if Log_switch=='Log':
            cbar.set_ticks([1e9,-1e9, 1e10,-1e10, 1e11,-1e11, 1e12,-1e12, 1e13,-1e13, tick_max, -tick_max])
            cbar.set_ticklabels(["1e9","-1e9",'1e10', '-1e10','1e11','-1e11','1e12', '-1e12', '1e13','-1e13', "{:.0e}".format(tick_max).replace('e+', 'e'), '-'+"{:.0e}".format(tick_max).replace('e+', 'e')])
        plt.xticks(np.arange(min(xx), max(xx)+1, 250))
        plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 200))
        plt.title('Direct current density Z', fontsize=22, y=1.08, pad=14 )
        axes = plt.gca()
        axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
        axes.set_xlim([0,z_axis_limit])
        plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
        plt.savefig(pathto+shot+'_CurrDens_Z_Direct_5e13.pdf',dpi=500,bbox_inches='tight')
        bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
        width, height = bbox.width, bbox.height
        plt.close()
        '''
        
        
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
            curr_max=5e13
            curr_min=-5e13
        ax=f.add_subplot(111)
        plt.imshow(((cv2.blur(circz,(1,1))))[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=used_colormap, norm=norm, vmax=curr_max, vmin=curr_min)
        cbar=plt.colorbar()
        cbar.ax.tick_params(labelsize=22)
        cbar.set_label(r'j$_{z}$ [A/m$^2]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
        plt.xlabel('z [$\mu$m]')
        plt.ylabel('r [$\mu$m]')
        plt.tick_params(axis='both', which='major', labelsize=20)
        plt.tick_params(axis='both', which='minor', labelsize=20)
        if Log_switch=='Log':
            cbar.set_ticks([1e9,-1e9, 1e10,-1e10, 1e11,-1e11, 1e12,-1e12, 1e13,-1e13, tick_max, -tick_max])
            cbar.set_ticklabels(["1e9","-1e9",'1e10', '-1e10','1e11','-1e11','1e12', '-1e12', '1e13','-1e13', "{:.0e}".format(tick_max).replace('e+', 'e'), '-'+"{:.0e}".format(tick_max).replace('e+', 'e')])
        for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
            ax.spines[side].set_linewidth(2)
        plt.xticks(np.arange(min(xx), max(xx)+1, 250))
        plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 200))
        plt.title('Direct current density Z', fontsize=22, y=1.08, pad=14 )
        axes = plt.gca()
        axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
        axes.set_xlim([0,z_axis_limit])
        plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
        plt.savefig(pathto+shot+'_CurrDens_Z_Direct.jpg',dpi=500,bbox_inches='tight')
        bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
        width, height = bbox.width, bbox.height
        plt.close()
        
        '''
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
        plt.xticks(np.arange(min(xx), max(xx)+1, 500))
        plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 250))
        plt.title('Direct current density Z', fontsize=22, y=1.08, pad=14 )
        axes = plt.gca()
        axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
        axes.set_xlim([0,z_axis_limit])
        plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
        plt.savefig(pathto+shot+'_CurrDens_Z_Direct_log.jpg',dpi=500,bbox_inches='tight')
        bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
        width, height = bbox.width, bbox.height
        plt.close()
        '''
        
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
        '''
        f = plt.figure()
        if Log_switch=='Log':
            norm = colors.LogNorm(1e9, )
            max_order=len(str(int(np.amax(fullcurr))))-1
            tick_max=(np.floor(np.amax(fullcurr)/10**(max_order)))*10**(max_order)
            if tick_max==1e9 or tick_max==1e10 or tick_max==1e11  or tick_max==1e12 or tick_max==1e13:
                tick_max=1e5*tick_max
            curr_max=None
            curr_min=None    
        if Log_switch=='Lin':
            norm=None
            curr_max=1e13
            curr_min=0
        ax=f.add_subplot(111)
        plt.imshow(((cv2.blur(fullcurr*(fullcurr>0),(1,1))))[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=newcm1, norm=norm, vmax=curr_max, vmin=curr_min)
        cbar=plt.colorbar()
        cbar.ax.tick_params(labelsize=22)
        cbar.set_label(r'j$_{rz}$ [A/m$^2]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
        plt.xlabel('z [$\mu$m]')
        plt.ylabel('r [$\mu$m]')
        plt.tick_params(axis='both', which='major', labelsize=20)
        plt.tick_params(axis='both', which='minor', labelsize=20)
        for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
            ax.spines[side].set_linewidth(2)
        if Log_switch=='Log':
            cbar.set_ticks([1e9, 1e10, 1e11, 1e12, 1e13, tick_max])
            cbar.set_ticklabels(["1e9",'1e10', '1e11','1e10', '1e13', "{:.0e}".format(tick_max).replace('e+', 'e')])
        plt.xticks(np.arange(min(xx), max(xx)+1, 500))
        plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 250))
        plt.title('Direct current density RZ', fontsize=22, y=1.08, pad=14)
        axes = plt.gca()
        axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
        axes.set_xlim([0,z_axis_limit])
        plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
        plt.savefig(pathto+shot+'_CurrDens_RZ_Direct_log.jpg',dpi=500,bbox_inches='tight')
        bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
        width, height = bbox.width, bbox.height
        plt.close()
        
        f = plt.figure()
        if Log_switch=='Log':
            norm = colors.LogNorm(1e9, )
            max_order=len(str(int(-np.amin(fullcurr))))-1
            tick_max=(np.floor(-np.amin(fullcurr)/10**(max_order)))*10**(max_order)
            if tick_max==1e9 or tick_max==1e10 or tick_max==1e11  or tick_max==1e12 or tick_max==1e13:
                tick_max=1e5*tick_max
            curr_max=None
            curr_min=None    
        if Log_switch=='Lin':
            norm=None
            curr_max=1e13
            curr_min=0
        ax=f.add_subplot(111)
        plt.imshow((-1*(cv2.blur(fullcurr*(fullcurr<0),(1,1))))[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=newcm1, norm=norm, vmax=curr_max, vmin=curr_min)
        cbar=plt.colorbar()
        cbar.ax.tick_params(labelsize=22)
        cbar.set_label(r'j$_{rz}$ [A/m$^2]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
        plt.xlabel('z [$\mu$m]')
        plt.ylabel('r [$\mu$m]')
        plt.tick_params(axis='both', which='major', labelsize=20)
        plt.tick_params(axis='both', which='minor', labelsize=20)
        for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
            ax.spines[side].set_linewidth(2)
        if Log_switch=='Log':
            cbar.set_ticks([1e9, 1e10, 1e11, 1e12, 1e13, tick_max])
            cbar.set_ticklabels(["1e9",'1e10', '1e11','1e10', '1e13', "{:.0e}".format(tick_max).replace('e+', 'e')])
        plt.xticks(np.arange(min(xx), max(xx)+1, 500))
        plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 250))
        plt.title('Return current density RZ', fontsize=22, y=1.08, pad=14 )
        axes = plt.gca()
        axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
        axes.set_xlim([0,z_axis_limit])
        plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
        plt.savefig(pathto+shot+'_CurrDens_RZ_Return_log.jpg',dpi=500,bbox_inches='tight')
        bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
        width, height = bbox.width, bbox.height
        plt.close()
        '''
        
        #A1.save(xx,yy,zz, fullcurr, pathto, shot+'_CurrDens_RZ.dat')
        #A1.save(xx,yy,zz, circz, pathto, shot+'_CurrDens_Z.dat')
        #A1.save(xx,yy,zz, circrad, pathto, shot+'_CurrDens_R.dat')
        
        '''
        f = plt.figure()
        ax=f.add_subplot(111)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z[:leftright_len]/1e6,color='blue',label='direct') 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z[:leftright_len]/1e6,'red',label='return')
        fig = plt.gcf()
        plt.title('Currents Z')
        plt.xlabel('z [$\mu$m]')
        plt.ylim(top=5, bottom=-5)
        plt.xlim(left=0)
        plt.ylabel('I$_{z}$[MA]', fontweight='bold')
        plt.legend(fontsize=25, loc="upper right")
        plt.text(0.65,0.8,"t=" + str(delay) + " ps", fontsize=26, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65, 0.18, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        set_size(width, height)
        plt.savefig(pathto+shot+'_Currents_Z.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        f = plt.figure()
        ax=f.add_subplot(111) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_rz[:leftright_len]/1e6,color='blue',label='direct') 
        plt.title('Currents RZ')
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_rz[:leftright_len]/1e6,'red',label='return')
        fig = plt.gcf()
        plt.ylim(top=5, bottom=-5)
        plt.xlim(left=0)
        plt.xlabel('z [$\mu$m]')
        plt.ylabel('I$_{rz}$[MA]', fontweight='bold')
        plt.legend(fontsize=25, loc="upper right")
        plt.text(0.65,0.8,"t=" + str(delay) + " ps", fontsize=26, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65, 0.18, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        set_size(width, height)
        plt.savefig(pathto+shot+'_Currents_RZ.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        f = plt.figure()
        ax=f.add_subplot(111) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_r1[:leftright_len]/1e6,color='blue',label='direct') 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_r1[:leftright_len]/1e6,'red',label='return')
        fig = plt.gcf()
        plt.title('Currents R')
        plt.ylim(top=2, bottom=-2)
        plt.xlim(left=0)
        plt.xlabel('z [$\mu$m]')
        plt.ylabel('I$_{r}$[MA]', fontweight='bold')
        plt.text(0.65,0.8,"t=" + str(delay) + " ps", fontsize=26, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65, 0.18, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.legend(fontsize=25, loc="upper right")
        set_size(width, height)
        plt.savefig(pathto+shot+'_Currents_R.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        f = plt.figure()
        ax=f.add_subplot(111) 
        plt.plot(np.arange(512)*abs(yy[1]-yy[1025]),totcurdir_r[:leftright_len]/1e6,color='blue',label='direct') 
        plt.plot(np.arange(512)*abs(yy[1]-yy[1025]),totcurinv_r[:leftright_len]/1e6,'red',label='return')
        fig = plt.gcf()
        plt.title('Currents R')
        plt.ylim(top=2, bottom=-2)
        plt.xlim(left=0)
        plt.xlabel('r [$\mu$m]')
        plt.ylabel('I$_{r}$[MA]', fontweight='bold')
        plt.text(0.65,0.8,"t=" + str(delay) + " ps", fontsize=26, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65, 0.18, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.legend(fontsize=25, loc="upper right")
        set_size(width, height)
        plt.savefig(pathto+shot+'_Currents_R.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        '''
        #№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№ 300 cylinder!! №№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№
        
        totcurdir_z_300,totcurinv_z_300=MF.integrate_current(circz, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=300e-6) #diameter in m
        #totcurdir_rz_300,totcurinv_rz_300=MF.integrate_current(fullcurr, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=300e-6)
        #totcurdir_r_300,totcurinv_r_300=MF.integrate_current_R(circrad, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=300e-6)
        
        '''
        f = plt.figure()
        ax=f.add_subplot(111)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z_300[:leftright_len]/1e6,color='blue',label='direct') 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z_300[:leftright_len]/1e6,'red',label='return')
        fig = plt.gcf()
        plt.title('Currents Z in d=300um')
        plt.xlabel('z [$\mu$m]')
        plt.ylim(top=1, bottom=-1)
        plt.xlim(left=0)
        plt.ylabel('I$_{z}$[MA]', fontweight='bold')
        plt.legend(fontsize=25, loc="upper right")
        plt.text(0.65,0.8,"t=" + str(delay) + " ps", fontsize=26, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65, 0.18, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        set_size(width, height)
        plt.savefig(pathto+shot+'_Currents_Z_d=300um.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        f = plt.figure()
        ax=f.add_subplot(111) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_rz_300[:leftright_len]/1e6,color='blue',label='direct') 
        plt.title('Currents RZ in d=300um')
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_rz_300[:leftright_len]/1e6,'red',label='return')
        fig = plt.gcf()
        plt.ylim(top=1, bottom=-1)
        plt.xlim(left=0)
        plt.xlabel('z [$\mu$m]')
        plt.ylabel('I$_{rz}$[MA]', fontweight='bold')
        plt.legend(fontsize=25, loc="upper right")
        plt.text(0.65,0.8,"t=" + str(delay) + " ps", fontsize=26, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65, 0.18, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        set_size(width, height)
        plt.savefig(pathto+shot+'_Currents_RZ_d=300um.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        f = plt.figure()
        ax=f.add_subplot(111) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_r_300[:leftright_len]/1e6,color='blue',label='direct') 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_r_300[:leftright_len]/1e6,'red',label='return')
        fig = plt.gcf()
        plt.title('Currents R in d=300um')
        plt.ylim(top=1, bottom=-1)
        plt.xlim(left=0)
        plt.xlabel('z [$\mu$m]')
        plt.ylabel('I$_{r}$[MA]', fontweight='bold')
        plt.text(0.65,0.8,"t=" + str(delay) + " ps", fontsize=26, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65, 0.18, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.legend(fontsize=25, loc="upper right")
        set_size(width, height)
        plt.savefig(pathto+shot+'_Currents_R, d=300um.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        '''
        
        #№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№ FULL MINUS 300!!! №№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№
        
        '''f = plt.figure()
        ax=f.add_subplot(111)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),(totcurdir_z-totcurdir_z_300)[:leftright_len]/1e6,color='blue',label='direct') 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),(totcurinv_z-totcurinv_z_300)[:leftright_len]/1e6,'red',label='return')
        fig = plt.gcf()
        plt.title('Currents Z OUTSIDE OF d=300um')
        plt.xlabel('z [$\mu$m]')
        plt.ylim(top=10, bottom=-10)
        plt.xlim(left=0)
        plt.ylabel('I$_{z}$[MA]', fontweight='bold')
        plt.legend(fontsize=25, loc="upper right")
        plt.text(0.65,0.8,"t=" + str(delay) + " ps", fontsize=26, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65, 0.18, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        set_size(width, height)
        plt.savefig(pathto+shot+'_Currents_Z_outside_d=300um.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        f = plt.figure()
        ax=f.add_subplot(111) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),(totcurdir_rz-totcurdir_rz_300)[:leftright_len]/1e6,color='blue',label='direct') 
        plt.title('Currents RZ OUTSIDE OF d=300um')
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),(totcurinv_rz-totcurinv_rz_300)[:leftright_len]/1e6,'red',label='return')
        fig = plt.gcf()
        plt.ylim(top=10, bottom=-10)
        plt.xlim(left=0)
        plt.xlabel('z [$\mu$m]')
        plt.ylabel('I$_{rz}$[MA]', fontweight='bold')
        plt.legend(fontsize=25, loc="upper right")
        plt.text(0.65,0.8,"t=" + str(delay) + " ps", fontsize=26, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65, 0.18, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        set_size(width, height)
        plt.savefig(pathto+shot+'_Currents_RZ_outside_d=300um.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        f = plt.figure()
        ax=f.add_subplot(111) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),(totcurdir_r-totcurdir_r_300)[:leftright_len]/1e6,color='blue',label='direct') 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),(totcurinv_r-totcurinv_r_300)[:leftright_len]/1e6,'red',label='return')
        fig = plt.gcf()
        plt.title('Currents R OUTSIDE OF d=300um')
        plt.ylim(top=10, bottom=-10)
        plt.xlim(left=0)
        plt.xlabel('z [$\mu$m]')
        plt.ylabel('I$_{r}$[MA]', fontweight='bold')
        plt.text(0.65,0.8,"t=" + str(delay) + " ps", fontsize=26, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65, 0.18, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.legend(fontsize=25, loc="upper right")
        set_size(width, height)
        plt.savefig(pathto+shot+'_Currents_R_outside_d=300um.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        
        '''
        #№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№ 500 cylinder №№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№
        totcurdir_z_500,totcurinv_z_500=MF.integrate_current(circz, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=500e-6) #diameter in m
        #totcurdir_rz_500,totcurinv_rz_500=MF.integrate_current(fullcurr, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=500e-6)
        #totcurdir_r_500,totcurinv_r_500=MF.integrate_current(circrad, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=500e-6)
        '''
        f = plt.figure()
        ax=f.add_subplot(111)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z_500[:leftright_len]/1e6,color='blue',label='direct') 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z_500[:leftright_len]/1e6,'red',label='return')
        fig = plt.gcf()
        plt.title('Currents Z in d=500um')
        plt.xlabel('z [$\mu$m]')
        plt.ylim(top=1, bottom=-1)
        plt.xlim(left=0)
        plt.ylabel('I$_{z}$[MA]', fontweight='bold')
        plt.legend(fontsize=25, loc="upper right")
        plt.text(0.65,0.8,"t=" + str(delay) + " ps", fontsize=26, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65, 0.18, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        set_size(width, height)
        plt.savefig(pathto+shot+'_Currents_Z_d=500um.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        f = plt.figure()
        ax=f.add_subplot(111) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_rz_500[:leftright_len]/1e6,color='blue',label='direct') 
        plt.title('Currents RZ in d=500um')
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_rz_500[:leftright_len]/1e6,'red',label='return')
        fig = plt.gcf()
        plt.ylim(top=1, bottom=-1)
        plt.xlim(left=0)
        plt.xlabel('z [$\mu$m]')
        plt.ylabel('I$_{rz}$[MA]', fontweight='bold')
        plt.legend(fontsize=25, loc="upper right")
        plt.text(0.65,0.8,"t=" + str(delay) + " ps", fontsize=26, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65, 0.18, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        set_size(width, height)
        plt.savefig(pathto+shot+'_Currents_RZ_d=500um.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        f = plt.figure()
        ax=f.add_subplot(111) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_r_500[:leftright_len]/1e6,color='blue',label='direct') 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_r_500[:leftright_len]/1e6,'red',label='return')
        fig = plt.gcf()
        plt.title('Currents R in d=500um')
        plt.ylim(top=1, bottom=-1)
        plt.xlim(left=0)
        plt.xlabel('z [$\mu$m]')
        plt.ylabel('I$_{r}$[MA]', fontweight='bold')
        plt.text(0.65,0.8,"t=" + str(delay) + " ps", fontsize=26, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65, 0.18, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.legend(fontsize=25, loc="upper right")
        set_size(width, height)
        plt.savefig(pathto+shot+'_Currents_R, d=500um.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        '''
        
        #№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№ FULL MINUS 500!!! №№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№
        '''f = plt.figure()
        ax=f.add_subplot(111)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),(totcurdir_z-totcurdir_z_500)[:leftright_len]/1e6,color='blue',label='direct') 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),(totcurinv_z-totcurinv_z_500)[:leftright_len]/1e6,'red',label='return')
        fig = plt.gcf()
        plt.title('Currents Z OUTSIDE OF d=500um')
        plt.xlabel('z [$\mu$m]')
        plt.ylim(top=10, bottom=-10)
        plt.xlim(left=0)
        plt.ylabel('I$_{z}$[MA]', fontweight='bold')
        plt.legend(fontsize=25, loc="upper right")
        plt.text(0.65,0.8,"t=" + str(delay) + " ps", fontsize=26, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65, 0.18, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        set_size(width, height)
        plt.savefig(pathto+shot+'_Currents_Z_outside_d=500um.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        f = plt.figure()
        ax=f.add_subplot(111) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),(totcurdir_rz-totcurdir_rz_500)[:leftright_len]/1e6,color='blue',label='direct') 
        plt.title('Currents RZ OUTSIDE OF d=500um')
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),(totcurinv_rz-totcurinv_rz_500)[:leftright_len]/1e6,'red',label='return')
        fig = plt.gcf()
        plt.ylim(top=10, bottom=-10)
        plt.xlim(left=0)
        plt.xlabel('z [$\mu$m]')
        plt.ylabel('I$_{rz}$[MA]', fontweight='bold')
        plt.legend(fontsize=25, loc="upper right")
        plt.text(0.65,0.8,"t=" + str(delay) + " ps", fontsize=26, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65, 0.18, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        set_size(width, height)
        plt.savefig(pathto+shot+'_Currents_RZ_outside_d=500um.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        f = plt.figure()
        ax=f.add_subplot(111) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),(totcurdir_r-totcurdir_r_500)[:leftright_len]/1e6,color='blue',label='direct') 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),(totcurinv_r-totcurinv_r_500)[:leftright_len]/1e6,'red',label='return')
        fig = plt.gcf()
        plt.title('Currents R OUTSIDE OF d=500um')
        plt.ylim(top=10, bottom=-10)
        plt.xlim(left=0)
        plt.xlabel('z [$\mu$m]')
        plt.ylabel('I$_{r}$[MA]', fontweight='bold')
        plt.text(0.65,0.8,"t=" + str(delay) + " ps", fontsize=26, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65,0.1,"$E_{L}$=" + str(Energy) + " J", fontsize=30, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.text(0.65, 0.18, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
        plt.legend(fontsize=25, loc="upper right")
        set_size(width, height)
        plt.savefig(pathto+shot+'_Currents_R_outside_d=500um.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        '''
        ################ DIAMETER = 1000 ############################
        
        totcurdir_z_1000,totcurinv_z_1000=MF.integrate_current(circz, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=1000e-6) #diameter in m
        #totcurdir_rz_1000,totcurinv_rz_1000=MF.integrate_current(fullcurr, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=1000e-6)
        #totcurdir_r_1000,totcurinv_r_1000=MF.integrate_current(circrad, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=1000e-6)
        
        ######################################## Z ###############################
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
        #plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z_1000[:leftright_len]/1e6,color='darkviolet',label='dir in 1000 um',linewidth=2) 
        #plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z_1000[:leftright_len]/1e6,'red',label='ret in 1000 um',linewidth=2)
        #plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z_500[:leftright_len]/1e6,color='blue',label='dir in 500 um',linewidth=2) 
        #plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z_500[:leftright_len]/1e6,'darksalmon',label='ret in 500 um',linewidth=2)
        #plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z_300[:leftright_len]/1e6,color='cyan',label='dir in 300 um',linewidth=2) 
        #plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z_300[:leftright_len]/1e6,'peachpuff',label='ret in 300 um',linewidth=2)
        fig = plt.gcf()
        plt.title('Currents Z')
        plt.xlabel('z [$\mu$m]')
        plt.ylim(top=5, bottom=-5)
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
        plt.xticks(np.arange(min(xx),z_axis_limit+1, 200))
        plt.savefig(pathto+'Z_current\\'+shot+'_Currents_Z.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        f = plt.figure()
        ax=f.add_subplot(111)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z[:leftright_len]/1e6,color='blue',label='dir',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z[:leftright_len]/1e6,'red',label='ret',linewidth=2)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z_500[:leftright_len]/1e6,color='indigo',label='dir in 500 um',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z_500[:leftright_len]/1e6,'orange',label='ret in 500 um',linewidth=2)
        fig = plt.gcf()
        plt.title('Currents Z')
        plt.xlabel('z [$\mu$m]')
        plt.ylim(top=5, bottom=-5)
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
        plt.xticks(np.arange(min(xx), z_axis_limit+1, 500))
        plt.savefig(pathto+'Z_current\\'+shot+'_Currents_Z_and_in_cylinder500.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        f = plt.figure()
        ax=f.add_subplot(111)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z[:leftright_len]/1e6,color='blue',label='dir',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z[:leftright_len]/1e6,'red',label='ret',linewidth=2)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z_300[:leftright_len]/1e6,color='indigo',label='dir in 300 um',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z_300[:leftright_len]/1e6,'orange',label='ret in 300 um',linewidth=2)
        fig = plt.gcf()
        plt.title('Currents Z')
        plt.xlabel('z [$\mu$m]')
        plt.ylim(top=5, bottom=-5)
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
        plt.xticks(np.arange(min(xx), z_axis_limit+1, 500))
        plt.savefig(pathto+'Z_current\\'+shot+'_Currents_Z_and_in_cylinder300.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        f = plt.figure()
        ax=f.add_subplot(111)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z[:leftright_len]/1e6,color='blue',label='dir',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z[:leftright_len]/1e6,'red',label='ret',linewidth=2)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z_1000[:leftright_len]/1e6,color='indigo',label='dir in 1000 um',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z_1000[:leftright_len]/1e6,'orange',label='ret in 1000 um',linewidth=2)
        fig = plt.gcf()
        plt.title('Currents Z')
        plt.xlabel('z [$\mu$m]')
        plt.ylim(top=5, bottom=-5)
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
        plt.xticks(np.arange(min(xx), z_axis_limit+1, 500))
        plt.savefig(pathto+'Z_current\\'+shot+'_Currents_Z_and_in_cylinder1000.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        
        
        ####################### RZ ######################
        '''
        try:
            os.mkdir(pathto+'RZ_current\\')
        except:
            print('RZ current folder already exist')
        f = plt.figure()
        ax=f.add_subplot(111)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]), np.arange(leftright_len)*abs(xx[1]-xx[2])*0, color='darkgrey')
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_rz[:leftright_len]/1e6,color='black',label='dir',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_rz[:leftright_len]/1e6,'firebrick',label='ret',linewidth=2)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_rz_1000[:leftright_len]/1e6,color='darkviolet',label='dir in 1000 um',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_rz_1000[:leftright_len]/1e6,'red',label='ret in 1000 um',linewidth=2)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_rz_500[:leftright_len]/1e6,color='blue',label='dir in 500 um',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_rz_500[:leftright_len]/1e6,'darksalmon',label='ret in 500 um',linewidth=2)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_rz_300[:leftright_len]/1e6,color='cyan',label='dir in 300 um',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_rz_300[:leftright_len]/1e6,'peachpuff',label='ret in 300 um',linewidth=2)
        fig = plt.gcf()
        plt.title('Currents RZ')
        plt.xlabel('z [$\mu$m]')
        plt.ylim(top=2, bottom=-2)
        plt.xlim(left=0, right=z_axis_limit)
        plt.ylabel('I$_{rz}$[MA]', fontweight='bold')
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
        plt.xticks(np.arange(min(xx), max(xx)+1, 500))
        
        plt.savefig(pathto+'RZ_current\\'+shot+'_Currents_RZ_and_all_cylinders.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        f = plt.figure()
        ax=f.add_subplot(111)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_rz[:leftright_len]/1e6,color='blue',label='dir',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_rz[:leftright_len]/1e6,'red',label='ret',linewidth=2)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_rz_500[:leftright_len]/1e6,color='indigo',label='dir in 500 um',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_rz_500[:leftright_len]/1e6,'orange',label='ret in 500 um',linewidth=2)
        fig = plt.gcf()
        plt.title('Currents RZ')
        plt.xlabel('z [$\mu$m]')
        plt.ylim(top=2, bottom=-2)
        plt.xlim(left=0, right=z_axis_limit)
        plt.ylabel('I$_{rz}$[MA]', fontweight='bold')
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
        plt.xticks(np.arange(min(xx), max(xx)+1, 500))
        plt.savefig(pathto+'RZ_current\\'+shot+'_Currents_RZ_and_in_cylinder500.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        f = plt.figure()
        ax=f.add_subplot(111)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_rz[:leftright_len]/1e6,color='blue',label='dir',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_rz[:leftright_len]/1e6,'red',label='ret',linewidth=2)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_rz_300[:leftright_len]/1e6,color='indigo',label='dir in 300 um',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_rz_300[:leftright_len]/1e6,'orange',label='ret in 300 um',linewidth=2)
        fig = plt.gcf()
        plt.title('Currents RZ')
        plt.xlabel('z [$\mu$m]')
        plt.ylim(top=2, bottom=-2)
        plt.xlim(left=0, right=z_axis_limit)
        plt.ylabel('I$_{rz}$[MA]', fontweight='bold')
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
        plt.xticks(np.arange(min(xx), max(xx)+1, 500))
        plt.savefig(pathto+'RZ_current\\'+shot+'_Currents_RZ_and_in_cylinder300.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        f = plt.figure()
        ax=f.add_subplot(111)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_rz[:leftright_len]/1e6,color='blue',label='dir',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_rz[:leftright_len]/1e6,'red',label='ret',linewidth=2)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_rz_1000[:leftright_len]/1e6,color='indigo',label='dir in 1000 um',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_rz_1000[:leftright_len]/1e6,'orange',label='ret in 1000 um',linewidth=2)
        fig = plt.gcf()
        plt.title('Currents RZ')
        plt.xlabel('z [$\mu$m]')
        plt.ylim(top=2, bottom=-2)
        plt.xlim(left=0, right=z_axis_limit)
        plt.ylabel('I$_{rz}$[MA]', fontweight='bold')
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
        plt.xticks(np.arange(min(xx), max(xx)+1, 500))
        plt.savefig(pathto+'RZ_current\\'+shot+'_Currents_RZ_and_in_cylinder1000.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        '''
        
        
        ###################### R ###################
        try:
            os.mkdir(pathto+'R_current\\')
        except:
            print('R current folder already exist')
        '''
        f = plt.figure()
        ax=f.add_subplot(111)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]), np.arange(leftright_len)*abs(xx[1]-xx[2])*0, color='darkgrey')
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_r[:leftright_len]/1e6,color='black',label='direct',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_r[:leftright_len]/1e6,'firebrick',label='return',linewidth=2)
        #plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_r_1000[:leftright_len]/1e6,color='darkviolet',label='dir in 1000 um',linewidth=2) 
        #plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_r_1000[:leftright_len]/1e6,'red',label='ret in 1000 um',linewidth=2)
        #plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_r_500[:leftright_len]/1e6,color='blue',label='dir in 500 um',linewidth=2) 
        #plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_r_500[:leftright_len]/1e6,'darksalmon',label='ret in 500 um',linewidth=2)
        #plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_r_300[:leftright_len]/1e6,color='cyan',label='dir in 300 um',linewidth=2) 
        #plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_r_300[:leftright_len]/1e6,'peachpuff',label='ret in 300 um',linewidth=2)
        fig = plt.gcf()
        plt.title('Currents R')
        plt.xlabel('z [$\mu$m]')
        plt.ylim(top=2, bottom=-2)
        plt.xlim(left=0, right=z_axis_limit)
        plt.ylabel('I$_{r}$[MA]', fontweight='bold')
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
        plt.xticks(np.arange(min(xx), max(xx)+1, 500))
        plt.savefig(pathto+'R_current\\'+shot+'_Currents_R_and_all_cylinders.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        '''
        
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
        plt.ylim(top=5, bottom=-5)
        plt.xlim(left=0, right=y_r_axis_limit)
        plt.tick_params(axis='both', which='major', labelsize=20)
        plt.tick_params(axis='both', which='minor', labelsize=20)
        for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
            ax.spines[side].set_linewidth(2)
        plt.xticks(np.arange(0, yyy_mkm_lim_new+1, 500))
        plt.savefig(pathto+'R_current\\'+shot+'_int_Currents_R.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        '''
        f = plt.figure()
        ax=f.add_subplot(111)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_r[:leftright_len]/1e6,color='blue',label='dir',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_r[:leftright_len]/1e6,'red',label='ret',linewidth=2)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_r_300[:leftright_len]/1e6,color='indigo',label='dir in 300 um',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_r_300[:leftright_len]/1e6,'orange',label='ret in 300 um',linewidth=2)
        fig = plt.gcf()
        plt.title('Currents R')
        plt.xlabel('z [$\mu$m]')
        plt.ylim(top=2, bottom=-2)
        plt.xlim(left=0, right=z_axis_limit)
        plt.ylabel('I$_{r}$[MA]', fontweight='bold')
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
        plt.xticks(np.arange(min(xx), max(xx)+1, 500))
        plt.savefig(pathto+'R_current\\'+shot+'_Currents_R_and_in_cylinder300.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        f = plt.figure()
        ax=f.add_subplot(111)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_r[:leftright_len]/1e6,color='blue',label='dir',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_r[:leftright_len]/1e6,'red',label='ret',linewidth=2)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_r_1000[:leftright_len]/1e6,color='indigo',label='dir in 1000 um',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_r_1000[:leftright_len]/1e6,'orange',label='ret in 1000 um',linewidth=2)
        fig = plt.gcf()
        plt.title('Currents R')
        plt.xlabel('z [$\mu$m]')
        plt.ylim(top=2, bottom=-2)
        plt.xlim(left=0, right=z_axis_limit)
        plt.ylabel('I$_{r}$[MA]', fontweight='bold')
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
        plt.xticks(np.arange(min(xx), max(xx)+1, 500))
        plt.savefig(pathto+'R_current\\'+shot+'_Currents_R_and_in_cylinder1000.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        '''
        
        '''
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
            if (file)==shot+'_Field-j_(ONLY-r).dat':
                print('plotting direct')
                TomDirect,_,_,_=A1.readfile(pathto+'Tomasz_Current\\',file, error=False)  
                f = plt.figure()
                if Log_switch=='Log':
                    norm = colors.LogNorm(1e9, 5e13)
                    curr_max=None
                    curr_min=None    
                if Log_switch=='Lin':
                    norm=None
                    curr_max=1e13
                    curr_min=-1e13
                ax=f.add_subplot(111) 
                axes = plt.gca()
                axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
                axes.set_xlim([0,z_axis_limit])
                plt.imshow(((cv2.blur(TomDirect,(1,1))))[updown_delta:1024-updown_delta,:leftright_len],extent=[0,leftright_len*abs(xx[1]-xx[2]),-((1024-updown_delta)/2)*abs(yy[1]-yy[1025]),((1024-updown_delta)/2)*abs(yy[1]-yy[1025])],cmap=used_colormap, norm=norm, vmax=curr_max, vmin=curr_min)
                cbar=plt.colorbar()
                cbar.ax.tick_params(labelsize=22)
                cbar.set_label(r'j [A/m$^2]$', labelpad=-55, y=1.09, rotation=0, fontweight='bold')
                plt.xlabel('z [$\mu$m]')
                plt.ylabel('r [$\mu$m]')
                plt.title('Direct RZ current density', fontsize=22 )
                plt.tick_params(axis='both', which='major', labelsize=20)
                plt.tick_params(axis='both', which='minor', labelsize=20)
                for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
                    ax.spines[side].set_linewidth(2)
                plt.xticks(np.arange(min(xx), max(xx)+1, 250))
                plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 250))
                plt.text(0.5,0.9,"t=" + str(delay) + " ps", fontsize=25, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
                plt.text(0.65,0.05,"$E_{L}$=" + str(Energy) + " J", fontsize=25, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
                plt.text(0.65, 0.13, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
                #plt.savefig(pathto+shot+'_DirectZCurrDensT.jpg',dpi=500,bbox_inches='tight')
                plt.close()
                
            if (file)==shot+'_Field-j_(TOTzr)-RETURN.dat':
                print('plotting return')
                TomReturn,_,_,_=A1.readfile(pathto+'Tomasz_Current\\',file, error=False)  
                f = plt.figure()
                if Log_switch=='Log':
                    norm = colors.LogNorm(1e9, 5e13)
                    curr_max=None
                    curr_min=None    
                if Log_switch=='Lin':
                    norm=None
                    curr_max=1e13
                    curr_min=-1e13
                ax=f.add_subplot(111) 
                plt.imshow(((cv2.blur(TomReturn,(1,1))))[updown_delta:1024-updown_delta,:leftright_len],extent=[0,leftright_len*abs(xx[1]-xx[2]),-((1024-updown_delta)/2)*abs(yy[1]-yy[1025]),((1024-updown_delta)/2)*abs(yy[1]-yy[1025])],cmap=used_colormap, norm=norm, vmax=curr_max, vmin=curr_min)
                cbar=plt.colorbar()
                cbar.ax.tick_params(labelsize=22)
                cbar.set_label(r'j [A/m$^2]$', labelpad=-55, y=1.09, rotation=0, fontweight='bold')
                plt.xlabel('z [$\mu$m]')
                plt.ylabel('r [$\mu$m]')
                plt.title('Return RZ current density', fontsize=22 )
        
                plt.tick_params(axis='both', which='major', labelsize=20)
                plt.tick_params(axis='both', which='minor', labelsize=20)
                for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
                    ax.spines[side].set_linewidth(2)
                plt.xticks(np.arange(min(xx), max(xx)+1, 250))
                plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 250))
                axes = plt.gca()
                axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
                axes.set_xlim([0,z_axis_limit])
                plt.text(0.5,0.9,"t=" + str(delay) + " ps", fontsize=25, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
                plt.text(0.65,0.05,"$E_{L}$=" + str(Energy) + " J", fontsize=25, fontweight='bold',bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
                plt.text(0.65, 0.13, shot, fontsize=20,bbox=props, horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
                #plt.savefig(pathto+shot+'_ReturnRZCurrDens.jpg',dpi=500,bbox_inches='tight')
                plt.close()
                        
        for file in onlyfiles:
            set1 = set(file)
            set2 = set(shot)
            if (set2.issubset(set1)):
                print('del')
                os.remove(Current_Soft+file)
        
        '''
        
        
        '''
        
        import reverse_interferogram as RI
        stretched_ref,_,_=A1.stretch_1024(imageref)
        real_int = cv2.imread(pathto+shot+'.tif')
        
        phase_from_density=RI.phase_back(density, pixel_size=abs(yy[1]-yy[1025])*1e-4)
        angle_from_field=RI.angle_back(density,field11,pixel_size=abs(yy[1]-yy[1025])*1e-4)
        Back1=RI.synt_int_creat(pathto,shot, stretched_ref, angle_from_field, phase_from_density, init_angle, np.shape(real_int)[0:2][::-1], yy[-1], xx[-1], y_r_axis_limit, z_axis_limit, 'B_REVERSED')
        try:
            Back2=RI.synt_int_creat(pathto,shot, stretched_ref, angle_or, phase, init_angle, np.shape(real_int)[0:2][::-1], yy[-1], xx[-1], y_r_axis_limit, z_axis_limit, 'INIT_DATA_NONCOR')
            Back3=RI.synt_int_creat(pathto,shot,stretched_ref, Spart_or, phase, init_angle, np.shape(real_int)[0:2][::-1],yy[-1],xx[-1], y_r_axis_limit, z_axis_limit, 'INIT_DATA_COR')
        except:
            print('no phase file')
        
        
        shape= np.shape(real_int)[0:2][::-1]
        pixels_z=int((shape[0]/ xx[-1])*z_axis_limit)
        pixels_y=int((shape[1]/yy[-1])*y_r_axis_limit)
        real_int_reshaped=np.zeros((pixels_y,pixels_z,3))
        
        if pixels_z<=shape[0] and pixels_y<=shape[1]:
                real_int_reshaped[:,:,:]=real_int[int((shape[1]-pixels_y)/2):int((pixels_y+shape[1])/2),:pixels_z,:]
                
        if pixels_z>shape[0] and pixels_y>shape[1]:
                real_int_reshaped[int((pixels_y-shape[1])/2):int((pixels_y+shape[1])/2), :shape[0], :]=real_int[:,:,:]
            
        if pixels_z<=shape[0] and pixels_y>shape[1]:
                real_int_reshaped[int((pixels_y-shape[1])/2):int((pixels_y+shape[1])/2), :,:]=real_int[:,:pixels_z,:]
                
        if pixels_z>shape[0] and pixels_y<=shape[1]:
                real_int_reshaped[:, :shape[0],:]=real_int[int((shape[1]-pixels_y)/2):int((pixels_y+shape[1])/2),:,:]
        
        plt.imshow(real_int_reshaped.astype(np.uint8))
        plt.show()
        cv2.imwrite(pathto+shot+'_exp+cut'+'.tif', real_int_reshaped) 
        '''
        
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
        '''norm = matplotlib.colors.LogNorm(vmin=1e9,clip=False)
        fig, ax = plt.subplots()
        q = ax.quiver(circz1/abs(fullcurr1), circrad1/abs(fullcurr1), (np.hypot(circz1, circrad1)),cmap=newcm1,
                  width=0.003, headwidth=3, norm=norm)
        cb = plt.colorbar(q, norm=norm)
        plt.savefig(pathto+shot+'_TEST ARROWS_by10.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        '''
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
        
        
        
        
        
        
        
        
        
        circrad[:513,:]=-circrad[:513,:] # because the correct current was calculated for 512:
        
        
        mask = result01.copy()
        mask = mask * 1.6e-19 * 3e10 * 1e4
        
        
        
        circz = circz*(np.abs(circz)<mask)
        circrad = circrad*(np.abs(circrad)<mask)
        fullcurr = fullcurr*(np.abs(fullcurr)<mask)
        
        
        totcurdir_z,totcurinv_z=MF.integrate_current(circz, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=False)
        totcurdir_r,totcurinv_r=MF.integrate_current_R(circrad, pixel_size_r=abs(yy[1]-yy[1025])*1e-6, pixel_size_z=abs(xx[1]-xx[2])*1e-6,diameter=False)
        
        
        ####################### CURRENTS IN LOG
        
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
            curr_max=1e14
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
        plt.savefig(pathto+shot+'_CurrDens_Z_Direct14_MASK.jpg',dpi=500,bbox_inches='tight')
        bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
        width, height = bbox.width, bbox.height
        plt.close()
        
        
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
            curr_max=5e13
            curr_min=-5e13
        ax=f.add_subplot(111)
        plt.imshow(((cv2.blur(circz,(1,1)))*resultshape_smaller)[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=used_colormap, norm=norm, vmax=curr_max, vmin=curr_min)
        cbar=plt.colorbar()
        cbar.ax.tick_params(labelsize=22)
        cbar.set_label(r'j$_{z}$ [A/m$^2]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
        plt.xlabel('z [$\mu$m]')
        plt.ylabel('r [$\mu$m]')
        plt.tick_params(axis='both', which='major', labelsize=20)
        plt.tick_params(axis='both', which='minor', labelsize=20)
        if Log_switch=='Log':
            cbar.set_ticks([1e9, 1e10, 1e11, 1e12, 1e13, tick_max])
            cbar.set_ticklabels(["1e9",'1e10', '1e11','1e12', '1e13', "{:.0e}".format(tick_max).replace('e+', 'e')])
        for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
            ax.spines[side].set_linewidth(2)
        plt.xticks(np.arange(min(xx), max(xx)+1, 250))
        plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 200))
        plt.title('Direct current density Z', fontsize=22, y=1.08, pad=14 )
        axes = plt.gca()
        axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
        axes.set_xlim([0,z_axis_limit])
        plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
        plt.savefig(pathto+shot+'_CurrDens_Z_Direct_5e13_MASK.pdf',dpi=500,bbox_inches='tight')
        bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
        width, height = bbox.width, bbox.height
        plt.close()
        
        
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
            curr_max=5e13
            curr_min=-5e13
        ax=f.add_subplot(111)
        plt.imshow(((cv2.blur(circz,(1,1))))[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=used_colormap, norm=norm, vmax=curr_max, vmin=curr_min)
        cbar=plt.colorbar()
        cbar.ax.tick_params(labelsize=22)
        cbar.set_label(r'j$_{z}$ [A/m$^2]$', labelpad=-55, y=1.08, rotation=0, fontweight='bold')
        plt.xlabel('z [$\mu$m]')
        plt.ylabel('r [$\mu$m]')
        plt.tick_params(axis='both', which='major', labelsize=20)
        plt.tick_params(axis='both', which='minor', labelsize=20)
        if Log_switch=='Log':
            cbar.set_ticks([1e9,-1e9, 1e10,-1e10, 1e11,-1e11, 1e12,-1e12, 1e13,-1e13, tick_max, -tick_max])
            cbar.set_ticklabels(["1e9","-1e9",'1e10', '-1e10','1e11','-1e11','1e12', '-1e12', '1e13','-1e13', "{:.0e}".format(tick_max).replace('e+', 'e'), '-'+"{:.0e}".format(tick_max).replace('e+', 'e')])
        for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
            ax.spines[side].set_linewidth(2)
        plt.xticks(np.arange(min(xx), max(xx)+1, 250))
        plt.yticks(np.arange(-y_r_axis_limit,y_r_axis_limit+1, 200))
        plt.title('Direct current density Z', fontsize=22, y=1.08, pad=14 )
        axes = plt.gca()
        axes.set_ylim([-y_r_axis_limit,y_r_axis_limit])
        axes.set_xlim([0,z_axis_limit])
        plt.text(0.94,0.02,shot +'\nt=' + str(delay) + " ps\n" +"$E_{L}$=" + str(Energy) + " J" , fontsize=20, fontweight='bold',bbox=props, horizontalalignment='right', verticalalignment='bottom', transform = ax.transAxes)
        plt.savefig(pathto+shot+'_CurrDens_Z_Direct_MASK.jpg',dpi=500,bbox_inches='tight')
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
        plt.savefig(pathto+shot+'_CurrDens_Z_Return_log_MASK.jpg',dpi=500,bbox_inches='tight')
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
        plt.savefig(pathto+shot+'_CurrDens_R_Away_log_MASK.jpg',dpi=500,bbox_inches='tight')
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
        plt.savefig(pathto+shot+'_CurrDens_R_Return_log_MASK.jpg',dpi=500,bbox_inches='tight')
        bbox = ax.get_window_extent().transformed(f.dpi_scale_trans.inverted())
        width, height = bbox.width, bbox.height
        plt.close()
        
        
        #A1.save(xx,yy,zz, fullcurr, pathto, shot+'_CurrDens_RZ.dat')
        #A1.save(xx,yy,zz, circz, pathto, shot+'_CurrDens_Z_MASK.dat')
        #A1.save(xx,yy,zz, circrad, pathto, shot+'_CurrDens_R_MASK.dat')
        
        
        #№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№ 300 cylinder!! №№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№
        
        totcurdir_z_300,totcurinv_z_300=MF.integrate_current(circz, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=300e-6) #diameter in m
        #totcurdir_rz_300,totcurinv_rz_300=MF.integrate_current(fullcurr, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=300e-6)
        #totcurdir_r_300,totcurinv_r_300=MF.integrate_current_R(circrad, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=300e-6)
        
        
        #№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№ FULL MINUS 300!!! №№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№
        #№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№ 500 cylinder №№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№№
        totcurdir_z_500,totcurinv_z_500=MF.integrate_current(circz, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=500e-6) #diameter in m
        #totcurdir_rz_500,totcurinv_rz_500=MF.integrate_current(fullcurr, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=500e-6)
        #totcurdir_r_500,totcurinv_r_500=MF.integrate_current(circrad, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=500e-6)
        ################ DIAMETER = 1000 ############################
        
        totcurdir_z_1000,totcurinv_z_1000=MF.integrate_current(circz, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=1000e-6) #diameter in m
        #totcurdir_rz_1000,totcurinv_rz_1000=MF.integrate_current(fullcurr, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=1000e-6)
        #totcurdir_r_1000,totcurinv_r_1000=MF.integrate_current(circrad, pixel_size=abs(yy[1]-yy[1025])*1e-6, diameter=1000e-6)
        
        ######################################## Z ###############################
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
        #plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z_1000[:leftright_len]/1e6,color='darkviolet',label='dir in 1000 um',linewidth=2) 
        #plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z_1000[:leftright_len]/1e6,'red',label='ret in 1000 um',linewidth=2)
        #plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z_500[:leftright_len]/1e6,color='blue',label='dir in 500 um',linewidth=2) 
        #plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z_500[:leftright_len]/1e6,'darksalmon',label='ret in 500 um',linewidth=2)
        #plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z_300[:leftright_len]/1e6,color='cyan',label='dir in 300 um',linewidth=2) 
        #plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z_300[:leftright_len]/1e6,'peachpuff',label='ret in 300 um',linewidth=2)
        fig = plt.gcf()
        plt.title('Currents Z')
        plt.xlabel('z [$\mu$m]')
        plt.ylim(top=5, bottom=-5)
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
        plt.xticks(np.arange(min(xx),z_axis_limit+1, 200))
        plt.savefig(pathto+'Z_current\\'+shot+'_Currents_Z_MASK.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        f = plt.figure()
        ax=f.add_subplot(111)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z[:leftright_len]/1e6,color='blue',label='dir',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z[:leftright_len]/1e6,'red',label='ret',linewidth=2)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z_500[:leftright_len]/1e6,color='indigo',label='dir in 500 um',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z_500[:leftright_len]/1e6,'orange',label='ret in 500 um',linewidth=2)
        fig = plt.gcf()
        plt.title('Currents Z')
        plt.xlabel('z [$\mu$m]')
        plt.ylim(top=5, bottom=-5)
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
        plt.xticks(np.arange(min(xx), z_axis_limit+1, 500))
        plt.savefig(pathto+'Z_current\\'+shot+'_Currents_Z_and_in_cylinder500_MASK.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        f = plt.figure()
        ax=f.add_subplot(111)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z[:leftright_len]/1e6,color='blue',label='dir',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z[:leftright_len]/1e6,'red',label='ret',linewidth=2)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z_300[:leftright_len]/1e6,color='indigo',label='dir in 300 um',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z_300[:leftright_len]/1e6,'orange',label='ret in 300 um',linewidth=2)
        fig = plt.gcf()
        plt.title('Currents Z')
        plt.xlabel('z [$\mu$m]')
        plt.ylim(top=5, bottom=-5)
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
        plt.xticks(np.arange(min(xx), z_axis_limit+1, 500))
        plt.savefig(pathto+'Z_current\\'+shot+'_Currents_Z_and_in_cylinder300_MASK.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        f = plt.figure()
        ax=f.add_subplot(111)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z[:leftright_len]/1e6,color='blue',label='dir',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z[:leftright_len]/1e6,'red',label='ret',linewidth=2)
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurdir_z_1000[:leftright_len]/1e6,color='indigo',label='dir in 1000 um',linewidth=2) 
        plt.plot(np.arange(leftright_len)*abs(xx[1]-xx[2]),totcurinv_z_1000[:leftright_len]/1e6,'orange',label='ret in 1000 um',linewidth=2)
        fig = plt.gcf()
        plt.title('Currents Z')
        plt.xlabel('z [$\mu$m]')
        plt.ylim(top=5, bottom=-5)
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
        plt.xticks(np.arange(min(xx), z_axis_limit+1, 500))
        plt.savefig(pathto+'Z_current\\'+shot+'_Currents_Z_and_in_cylinder1000_MASK.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        
        
        ###################### R ###################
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
        plt.ylim(top=5, bottom=-5)
        plt.xlim(left=0, right=y_r_axis_limit)
        plt.tick_params(axis='both', which='major', labelsize=20)
        plt.tick_params(axis='both', which='minor', labelsize=20)
        for side in ax.spines.keys():  # 'top', 'bottom', 'left', 'right'
            ax.spines[side].set_linewidth(2)
        plt.xticks(np.arange(0, yyy_mkm_lim_new+1, 500))
        plt.savefig(pathto+'R_current\\'+shot+'_int_Currents_R_MASK.jpg',dpi=500,bbox_inches='tight')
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
        plt.savefig(pathto+shot+'_Magnetic_field_energy_MASK.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        
        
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
        plt.savefig(pathto+shot+'_Current_RZ_all_arrows_MASK.jpg',dpi=500,bbox_inches='tight')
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
        plt.savefig(pathto+shot+'_Current_RZ_return_arrows_MASK.jpg',dpi=500,bbox_inches='tight')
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
        plt.savefig(pathto+shot+'_Current_RZ_direct_arrows_MASK.jpg',dpi=500,bbox_inches='tight')
        plt.close()
        
        
        calc_radius_max=510
        calc_lenght_max=1023
        const_k=2e-7 #H/A2
        mu0 = 1.25e-6
        
        from numba import jit, njit, prange
        
        px=abs(yy[1]-yy[1025])*1e-6
        @njit
        def curr_to_field_circul(j_distr):
            B_from_current=np.zeros((1024,1024))
            for i in prange(512, 512+calc_radius_max):
                  print(i)
                  for k in range(calc_lenght_max):
                      I_summa = 0
                      for i_ring in range(512, i+1):
                          I_summa += j_distr[i_ring, k]*2*math.pi*(i_ring-512+0.5)*px*px     
                      B_from_current[i,k] =  const_k * I_summa / ((i-512+0.5) * px)
                      #print(I_summa)
            B_from_current[:512,:]=B_from_current[512:,:][::-1] # Tesla
            return(B_from_current)
        
        
        field_my = curr_to_field_circul(circz)
        
        field_my = field_my*1e-2
        #field_my=-field_my
        #field_my=field_my*(field_my>0)
        
        f = plt.figure()
        ax=f.add_subplot(111)
        if Log_switch=='Log':
            norm = colors.LogNorm(0.01, )
            max_order=len(str(int(np.amax(field_my))))-1
            tick_max=int((np.floor(np.amax(field_my)/10**(max_order)))*10**(max_order))
            if tick_max==0.01 or tick_max==0.03 or tick_max==0.1  or tick_max==0.3 or tick_max==1 or tick_max==3:
                tick_max=1e5*tick_max
            
            field_max=20
            field_min=None    
        if Log_switch=='Lin':
            norm=None
            field_max=8
            field_min=0
        plt.imshow((field_my)[updown_delta:1024-updown_delta,:leftright_len],extent=[np.amin(xx),np.amax(xx),np.amin(yy),np.amax(yy)],cmap=newcm1, vmax=field_max, vmin=field_min, norm=norm)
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
        plt.savefig(pathto+shot+'_Field_from_current_log.png',dpi=500,bbox_inches='tight')
        plt.close()
        
        plt.plot(np.arange(1024)*abs(xx[1]-xx[2])-1875, field11[:,150], label='B-field')
        plt.plot(np.arange(1024)*abs(xx[1]-xx[2])-1875, (field_my)[:,150], label='B-field from current')
        plt.grid()
        plt.xlabel('y, um')
        plt.ylabel('B, MGs')
        plt.legend()
        plt.savefig(pathto+shot+'_B-field_orig+fromcurrentcut.png',dpi=500,bbox_inches='tight')
        plt.close()