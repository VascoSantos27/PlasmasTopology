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
import hypergeom_series as hyp
import scipy

#Font settings
font_path= "cambria-italic.ttf"
prop = fm.FontProperties(fname=font_path,style='italic',weight="bold",size=30)
plt.rcParams["font.style"]="italic"
boxprops = dict(facecolor='white', alpha=1.0,edgecolor='black',linewidth=3)

omega_B=3
odd=0.2
eps=1
S=1
n0=1
k=1#np.sqrt(omega_B/odd)-0.0000001
alpha=omega_B*eps/S
A=1

xmax=np.pi/(k)
xmin=-xmax
ymax=np.pi
ymin=-ymax


x=np.linspace(xmin,xmax,200)
y=np.linspace(ymin,ymax,200)

def transpose_matrix(matrix):
    
    # Use list comprehension to transpose the matrix
    transposed = [[matrix[row][col] for row in range(len(matrix))] for col in range(len(matrix[0]))]
    
    return transposed

#Kelvin Mode------------------------------------------------

def func(x,y):
    n=S/(2*n0)*A*(S*(1+np.exp(y/eps)))**(-alpha)
    u=A/2*(S*(1+np.exp(y/eps)))**(-alpha)
    v=0

    n=n*np.exp(-1j*k*x)
    u=u*np.exp(-1j*k*x)
    v=v*np.exp(-1j*k*x)

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]

    return sol
name="edge_kelvin_theo"

#Poincare Mode----------------------------------------------
"""omegas=ld.edge_disprel_solver(omega_B=omega_B,S=S,eps=eps,m=1,k=k)
w=np.max(omegas)
m=1
def func(x,y):
    
    c1=(omega_B**2)/(4*S**2*eps**2)-k*omega_B/(16*w*eps**3)
    c2=(omega_B**2)/(4*S**2*eps)
    c0=k**2-(w**2)/S**2+k*omega_B/(4*w*eps)+(omega_B**2)/(4*S**2)
    z=y+c1/(2*c2)

    hm=scipy.special.hermite(c2*z,m) #hermite of order m
    hm_1=scipy.special.hermite(c2*z,m-1) #hermite of order m-1

    v=A*np.exp(-(c2**2)*(z**2)/2)*hm(c2*z)
    q=-1j*A*np.exp*(-(z**2)*(c2**2)/2)/(w-S*k)*(2*S*m*c2*hm_1(c2*z)-(omega_B/(1+np.exp(-y/eps))+S*c2**2*z)*hm(c2*z))
    r=-1j*A*np.exp*(-(z**2)*(c2**2)/2)/(w-S*k)*(2*S*m*c2*hm_1(c2*z)+(omega_B/(1+np.exp(-y/eps))-S*c2**2*z)*hm(c2*z))

    u=(q-r)/2
    n=(n0/(2*S))*(q+r)

    n=n*np.exp(1j*k*x)
    u=u*np.exp(1j*k*x)
    v=v*np.exp(1j*k*x)

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]

    return sol
name="edge_poincare_theo"
"""
datan=[[func(x=i,y=j)[0] for j in y] for i in x]
datau=[[func(x=i,y=j)[1] for j in y] for i in x]
datav=[[func(x=i,y=j)[2] for j in y] for i in x]

datan=transpose_matrix(datan)/np.max(datan)
datau=transpose_matrix(datau)/np.max(datau)
datav=transpose_matrix(datav)#/np.max(datav)

fig,ax=plt.subplots(figsize=(9,9))
plt.imshow(datan[::-1], cmap="coolwarm",extent=[xmin,xmax,ymin,ymax],aspect=xmax/ymax)
#plt.xlim(1.05*xmin,1.05*xmax)
#plt.ylim(1.05*ymin,1.05*ymax)
plt.clim=(-1,1)
#plt.colorbar()
ax.set_xlabel("x/ϵ",size=30,fontproperties=prop)
ax.set_ylabel("y/ϵ",size=30,fontproperties=prop)
ax.set_xticks(labels=np.asarray(np.linspace(float(xmin), float(xmax),7)),ticks=np.asarray(np.linspace(float(xmin), float(xmax),7)),size=25,fontproperties=prop)
ax.set_xticks(labels=[" " for i in range(0,31)],ticks=np.asarray(np.linspace(float(xmin), float(xmax),31)),minor="True")
ax.set_yticks(labels=np.asarray(np.linspace(float(ymin), float(ymax),7)),ticks=np.asarray(np.linspace(float(ymin), float(ymax),7)),size=25,fontproperties=prop)
ax.set_yticks(labels=[" " for i in range(0,31)],ticks=np.asarray(np.linspace(float(ymin), float(ymax),31)),minor="True")
ax.set_xticklabels([f"{label:.2f}" for label in np.asarray(np.linspace(float(xmin), float(xmax),7))],fontproperties=prop)
ax.set_yticklabels([f"{label:.2f}" for label in np.asarray(np.linspace(float(ymin), float(ymax),7))],fontproperties=prop)
ax.tick_params(right=True, left=True, top=True, bottom=True, direction="in",width=3,length=6,pad=10,which="major")
ax.tick_params(right=True, left=True, top=True, bottom=True,direction="in",width=3,length=3,pad=10,which="minor")
for axis in ['top','bottom','left','right']:
    ax.spines[axis].set_linewidth(3)
U=[]
V=[]
X, Y = np.meshgrid(np.linspace(xmin, xmax, 20,endpoint=False), np.linspace(ymin, ymax, 20,endpoint=False))
for row in datau[::10]:
    U.append(row[::10])
for row in datav[::10]:
    V.append(row[::10])
U=np.array(U)
V=np.array(V)
plt.rcParams['contour.negative_linestyle'] = 'solid'
plt.contour(x,y,datan,levels=[-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75],colors="white",linewidths=2)
plt.quiver(X[1:,1:], Y[1:,1:], U[1:,1:], V[1:,1:], color='black',pivot="mid",scale=10*np.max(U))
width=np.log(19)
plt.plot([xmin*0.99,xmax*0.99],[width,width],color="green",linestyle="dashed",linewidth=2)
plt.plot([xmin*0.99,xmax*0.99],[-width,-width],color="green",linestyle="dashed",linewidth=2)
plt.plot([xmin*0.99,xmax*0.99],[0,0],color="red",linestyle="dashed",linewidth=2)
#ax.text(0.67, 0.95, "  η$_o$="+str(round(odd,1))+"  ", transform=ax.transAxes, fontsize=40,fontproperties=prop, verticalalignment='top',bbox=boxprops)
#ax.text(0.62, 0.95, "k=k$_{lim}$-0.1", transform=ax.transAxes, fontsize=40,fontproperties=prop, verticalalignment='top',bbox=boxprops)
#ax.text(0.67, 0.95, "  k=k$_{lim}$  ", transform=ax.transAxes, fontsize=40,fontproperties=prop, verticalalignment='top',bbox=boxprops)
#plt.title("η$_o$="+str(odd),fontproperties=prop,size=40)
plt.tight_layout()
plt.savefig("theo_modes/"+name+".png")
plt.close()