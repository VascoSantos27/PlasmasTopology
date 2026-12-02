import numpy as np
import matplotlib.pyplot as plt
import dedalus.public as d3
import logging
import os
import datetime
import time
import h5py
import shutil
import re
from PIL import Image
from matplotlib import rcParams
from matplotlib import font_manager as fm
import legendre_polys as leg
import init_conds as ini
import lin_disprel_solver as ld

#Font settings
font_path= "cambria-italic.ttf"
prop = fm.FontProperties(fname=font_path,style='italic',weight="bold",size=30)
plt.rcParams["font.style"]="italic"

#Method to transpose the matrices
def transpose_matrix(matrix):
    # Use list comprehension to transpose the matrix
    transposed = [[matrix[row][col] for row in range(len(matrix))] for col in range(len(matrix[0]))]
    return transposed

#One-sided edge reconstruction (dz(v)=0)--------------------------------------------------------------------------

#Kelvin Mode
"""funcn=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vderiv/modedata_ω_1.0000000000027192_k_1.0_μ^2_-8.99999999999456.h5",k=1,nphase=0,uphase=0,vphase=0)[0]
funcu=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vderiv/modedata_ω_1.0000000000027192_k_1.0_μ^2_-8.99999999999456.h5",k=1,nphase=0,uphase=0,vphase=0)[1]
funcv=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vderiv/modedata_ω_1.0000000000027192_k_1.0_μ^2_-8.99999999999456.h5",k=1,nphase=0,uphase=0,vphase=0)[2]"""

#Upper Yanai Mode
"""funcn=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vderiv/modedata_ω_1.77505690279117_k_1.0_μ^2_-6.849172991853418.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[0]
funcu=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vderiv/modedata_ω_1.77505690279117_k_1.0_μ^2_-6.849172991853418.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[1]
funcv=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vderiv/modedata_ω_1.77505690279117_k_1.0_μ^2_-6.849172991853418.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[2]"""

#Lower Yanai Mode
"""funcn=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vderiv/modedata_ω_-1.0001823252586444_k_1.0_μ^2_-8.999635316240212.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[0]
funcu=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vderiv/modedata_ω_-1.0001823252586444_k_1.0_μ^2_-8.999635316240212.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[1]
funcv=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vderiv/modedata_ω_-1.0001823252586444_k_1.0_μ^2_-8.999635316240212.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[2]"""

#Rossby Mode
"""funcn=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vderiv/modedata_ω_-0.7853410448635613_k_1.0_μ^2_-9.38323944325261.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[0]
funcu=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vderiv/modedata_ω_-0.7853410448635613_k_1.0_μ^2_-9.38323944325261.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[1]
funcv=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vderiv/modedata_ω_-0.7853410448635613_k_1.0_μ^2_-9.38323944325261.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[2]"""

#Rossby Mode with different parameters
"""funcn=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vderiv/modedata_ω_-0.13244199750025223_k_1.0_μ^2_-9.982459117298143.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[0]
funcu=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vderiv/modedata_ω_-0.13244199750025223_k_1.0_μ^2_-9.982459117298143.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[1]
funcv=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vderiv/modedata_ω_-0.13244199750025223_k_1.0_μ^2_-9.982459117298143.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[2]"""

#Anti-Kelvin Mode
"""funcn=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vderiv/modedata_ω_1.0000000000027192_k_1.0_μ^2_-8.99999999999456.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[0]
funcu=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vderiv/modedata_ω_1.0000000000027192_k_1.0_μ^2_-8.99999999999456.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[1]
funcv=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vderiv/modedata_ω_1.0000000000027192_k_1.0_μ^2_-8.99999999999456.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[2]"""

#Poincaré Mode
"""funcn=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vderiv/modedata_ω_2.756410414410868_k_1.0_μ^2_-2.4022016273273064.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[0]
funcu=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vderiv/modedata_ω_2.756410414410868_k_1.0_μ^2_-2.4022016273273064.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[1]
funcv=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vderiv/modedata_ω_2.756410414410868_k_1.0_μ^2_-2.4022016273273064.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[2]"""

#One-sided edge reconstruction v=0------------------------------------------------------------

#Kelvin Mode
"""funcn=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vflat/modedata_ω_0.9999999999990197_k_1.0_μ^2_-9.000000000001961.h5",k=1,nphase=0,uphase=0,vphase=0)[0]
funcu=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vflat/modedata_ω_0.9999999999990197_k_1.0_μ^2_-9.000000000001961.h5",k=1,nphase=0,uphase=0,vphase=0)[1]
funcv=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vflat/modedata_ω_0.9999999999990197_k_1.0_μ^2_-9.000000000001961.h5",k=1,nphase=0,uphase=0,vphase=0)[2]"""

#Rossby Mode
"""funcn=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vflat/modedata_ω_-0.2971542500083792_k_1.0_μ^2_-9.911699351701957.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[0]
funcu=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vflat/modedata_ω_-0.2971542500083792_k_1.0_μ^2_-9.911699351701957.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[1]
funcv=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vflat/modedata_ω_-0.2971542500083792_k_1.0_μ^2_-9.911699351701957.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[2]"""

#Rossby Mode with different parameters
"""funcn=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vflat/modedata_ω_-0.13244199750025223_k_1.0_μ^2_-9.982459117298143.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[0]
funcu=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vflat/modedata_ω_-0.13244199750025223_k_1.0_μ^2_-9.982459117298143.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[1]
funcv=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vflat/modedata_ω_-0.13244199750025223_k_1.0_μ^2_-9.982459117298143.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[2]"""

#Anti-Kelvin Mode
"""funcn=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vflat/modedata_ω_-1.0000000000001605_k_1.0_μ^2_-8.999999999999678.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[0]
funcu=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vflat/modedata_ω_-1.0000000000001605_k_1.0_μ^2_-8.999999999999678.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[1]
funcv=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vflat/modedata_ω_-1.0000000000001605_k_1.0_μ^2_-8.999999999999678.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[2]"""

#Poincaré Mode
"""funcn=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vflat/modedata_ω_2.398187669754368_k_1.0_μ^2_-4.248695900638114.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[0]
funcu=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vflat/modedata_ω_2.398187669754368_k_1.0_μ^2_-4.248695900638114.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[1]
funcv=lambda x,y: ini.ReadReconstructedModeEdgeOnesided(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_onesided_vflat/modedata_ω_2.398187669754368_k_1.0_μ^2_-4.248695900638114.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[2]"""

#Centered Edge reconstruction (v(z)=0)--------------------------------------------------------------

#Kelvin Mode
funcn=lambda x,y: -1*ini.ReadReconstructedModeEdge(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_vflat/modedata_ω_0.9999999999999857_k_1.0_μ^2_-9.000000000000028.h5",k=1,nphase=0,uphase=0,vphase=0)[0]
funcu=lambda x,y: ini.ReadReconstructedModeEdge(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_vflat/modedata_ω_0.9999999999999857_k_1.0_μ^2_-9.000000000000028.h5",k=1,nphase=0,uphase=0,vphase=0)[1]
funcv=lambda x,y: ini.ReadReconstructedModeEdge(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_vflat/modedata_ω_0.9999999999999857_k_1.0_μ^2_-9.000000000000028.h5",k=1,nphase=0,uphase=0,vphase=0)[2]
path="../modeprofiles_edge_vflat/kelvin.png"

#Rossby Mode
"""funcn=lambda x,y: ini.ReadReconstructedModeEdge(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_vflat/modedata_ω_-0.13227117539765015_k_1.0_μ^2_-9.982504336158923.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[0]
funcu=lambda x,y: ini.ReadReconstructedModeEdge(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_vflat/modedata_ω_-0.13227117539765015_k_1.0_μ^2_-9.982504336158923.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[1]
funcv=lambda x,y: ini.ReadReconstructedModeEdge(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_vflat/modedata_ω_-0.13227117539765015_k_1.0_μ^2_-9.982504336158923.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[2]
path="../modeprofiles_edge_vflat/rossby.png"
"""
#Rossby Mode with different parameters
"""funcn=lambda x,y: ini.ReadReconstructedModeEdge(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_vflat/modedata_ω_-0.24778958617108804_k_1.0_μ^2_-9.938600320985161.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[0]
funcu=lambda x,y: ini.ReadReconstructedModeEdge(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_vflat/modedata_ω_-0.24778958617108804_k_1.0_μ^2_-9.938600320985161.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[1]
funcv=lambda x,y: ini.ReadReconstructedModeEdge(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_vflat/modedata_ω_-0.24778958617108804_k_1.0_μ^2_-9.938600320985161.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[2]
path="../modeprofiles_edge_vflat/rossby2.png"
"""
#Anti-Kelvin Mode
"""funcn=lambda x,y: ini.ReadReconstructedModeEdge(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_vflat/modedata_ω_-1.00000000000023_k_1.0_μ^2_-8.99999999999954.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[0]
funcu=lambda x,y: ini.ReadReconstructedModeEdge(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_vflat/modedata_ω_-1.00000000000023_k_1.0_μ^2_-8.99999999999954.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[1]
funcv=lambda x,y: ini.ReadReconstructedModeEdge(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_vflat/modedata_ω_-1.00000000000023_k_1.0_μ^2_-8.99999999999954.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[2] 
path="../modeprofiles_edge_vflat/antikelvin.png"
"""
#Poincaré Mode
"""funcn=lambda x,y: ini.ReadReconstructedModeEdge(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_vflat/modedata_ω_1.0618535955544741_k_1.0_μ^2_-8.872466941608035.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[0]
funcu=lambda x,y: ini.ReadReconstructedModeEdge(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_vflat/modedata_ω_1.0618535955544741_k_1.0_μ^2_-8.872466941608035.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[1]
funcv=lambda x,y: ini.ReadReconstructedModeEdge(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_vflat/modedata_ω_1.0618535955544741_k_1.0_μ^2_-8.872466941608035.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[2]
path="../modeprofiles_edge_vflat/poincare.png" 
"""
#Poincaré Mode 2
"""funcn=lambda x,y: ini.ReadReconstructedModeEdge(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_vflat/modedata_ω_1.4041814730991657_k_1.0_μ^2_-8.028274390605057.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[0]
funcu=lambda x,y: ini.ReadReconstructedModeEdge(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_vflat/modedata_ω_1.4041814730991657_k_1.0_μ^2_-8.028274390605057.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[1]
funcv=lambda x,y: ini.ReadReconstructedModeEdge(xmax=np.pi,ymax=np.pi,nx=200,ny=200,
                    path="../modeprofiles_edge_vflat/modedata_ω_1.4041814730991657_k_1.0_μ^2_-8.028274390605057.h5",k=1,nphase=np.pi/2,uphase=np.pi/2,vphase=0)[2]
path="../modeprofiles_edge_vflat/poincare2.png"
"""

xmax=np.pi
xmin=-xmax
ymax=np.pi
ymin=-ymax
fig,ax=plt.subplots(1,1,figsize=(9,9))
xs=np.linspace(-np.pi,np.pi,200)
ys=np.linspace(-np.pi,np.pi,200)
#plt.imshow(transpose_matrix(funcn(xs,ys))[::-1]/np.max(transpose_matrix(funcn(xs,ys))[::-1]),extent=(-np.pi,np.pi,-np.pi,np.pi),aspect=1.0,cmap='RdYlBu_r')
plt.imshow(transpose_matrix(funcn(xs,ys))[::-1]/np.max(transpose_matrix(funcn(xs,ys))[::-1]),extent=(-np.pi,np.pi,-np.pi,np.pi),aspect=1.0,cmap="coolwarm")
#cbar=plt.colorbar()
#cbar.ax.set_title('$n/n_{max}$',fontsize=20,fontproperties=prop)
#plt.xlim(1.05*xmin,1.05*xmax)
#plt.ylim(1.05*ymin,1.05*ymax)
datau = funcu(xs,ys)
datav = (-1)*funcv(xs,ys)
datau=transpose_matrix(datau)
datav=transpose_matrix(datav)
U=[]
V=[]
for row in datau[::5]:
    U.append(row[::5])
for row in datav[::5]:
    V.append(row[::5])
X, Y = np.meshgrid(np.linspace(-np.pi, np.pi, 40,endpoint=False), np.linspace(-np.pi, np.pi, 40,endpoint=False))
plt.quiver(X, Y, U, V, color='black',pivot="mid",scale=10)
ax.set_xlabel("x/ϵ",size=30,fontproperties=prop)
ax.set_ylabel("y/ϵ",size=30,fontproperties=prop)
ax.set_xticks(labels=np.asarray(np.linspace(float(xmin), float(xmax),7)),ticks=np.asarray(np.linspace(float(xmin), float(xmax),7)),size=25,fontproperties=prop)
ax.set_xticks(labels=[" " for i in range(0,31)],ticks=np.asarray(np.linspace(float(xmin), float(xmax),31)),minor="True")
ax.set_yticks(labels=np.asarray(np.linspace(float(ymin), float(ymax),7)),ticks=np.asarray(np.linspace(float(ymin), float(ymax),7)),size=25,fontproperties=prop)
ax.set_yticks(labels=[" " for i in range(0,31)],ticks=np.asarray(np.linspace(float(ymin), float(ymax),31)),minor="True")
ax.set_xticklabels([f"{label:.2f}" for label in np.asarray(np.linspace(float(-np.pi), float(np.pi),7))],fontproperties=prop)
ax.set_yticklabels([f"{label:.2f}" for label in np.asarray(np.linspace(float(-np.pi), float(np.pi),7))],fontproperties=prop)
ax.tick_params(right=True, left=True, top=True, bottom=True, direction="in",width=3,length=6,pad=10,which="major")
ax.tick_params(right=True, left=True, top=True, bottom=True,direction="in",width=3,length=3,pad=10,which="minor")
for axis in ['top','bottom','left','right']:
    ax.spines[axis].set_linewidth(3)
"""plt.xlabel("$x/\epsilon$",size=20,fontproperties=prop)
plt.ylabel("$y/\epsilon$",size=20,fontproperties=prop)
plt.xticks(np.asarray(np.linspace(float(-np.pi), float(np.pi),7)),fontsize=10)
plt.yticks(np.asarray(np.linspace(float(-np.pi), float(np.pi),7)),fontsize=10)"""
plt.plot([-np.pi+0.01,np.pi-0.01],[np.log(19),np.log(19)],color="green",linestyle="dashed",linewidth=2)
plt.plot([-np.pi+0.01,np.pi-0.01],[-np.log(19),-np.log(19)],color="green",linestyle="dashed",linewidth=2)
plt.plot([-np.pi+0.01,np.pi-0.01],[0,0],color="darkred",linestyle="dashed",linewidth=2)
plt.tight_layout()
plt.savefig(path)