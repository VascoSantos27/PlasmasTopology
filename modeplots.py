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

xmax=np.pi
xmin=-xmax
ymax=np.pi
ymin=-np.pi

x=np.linspace(xmin,xmax,200)
y=np.linspace(ymin,ymax,200)

def transpose_matrix(matrix):
    
    # Use list comprehension to transpose the matrix
    transposed = [[matrix[row][col] for row in range(len(matrix))] for col in range(len(matrix[0]))]
    
    return transposed

datan=[[ini.KelvinModeInv(x=i,y=j,omega_B=3,n0=1,eps=1,k=1)[0] for j in y] for i in x]
datau=[[ini.KelvinModeInv(x=i,y=j,omega_B=3,n0=1,eps=1,k=1)[1] for j in y] for i in x]
datav=[[ini.KelvinModeInv(x=i,y=j,omega_B=3,n0=1,eps=1,k=1)[2] for j in y] for i in x]
datan=transpose_matrix(datan)/np.max(datan)
datau=transpose_matrix(datau)
datav=transpose_matrix(datav)

fig,ax=plt.subplots(figsize=(9,9))
plt.imshow(datan, cmap="coolwarm",extent=[xmin,xmax,ymin,ymax],aspect=xmax/ymax)
plt.xlim(1.05*xmin,1.05*xmax)
plt.ylim(1.05*ymin,1.05*ymax)
plt.clim=(-1,1)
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
umax=0
vmax=0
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
width=np.arctanh(0.95)
plt.plot([xmin*0.99,xmax*0.99],[width,width],color="green",linestyle="dashed",linewidth=2)
plt.plot([xmin*0.99,xmax*0.99],[-width,-width],color="green",linestyle="dashed",linewidth=2)
plt.tight_layout()
plt.savefig("theo_modes/kelvin.png")
plt.close()
"""omega_B=3
n0=1
eps=1
A=1
S=1
k=1
datan=[[]]
datau=[[]]
datav=[[]]
alpha=omega_B*eps/S
omegas=ld.disprel_solver(alpha=alpha,m=0,k=k)
w=np.max(omegas)
q=1j*((2*A*omega_B)/(w-S*k))*pow(np.cosh(y/eps),-alpha)*np.tanh(y/eps)
datan=(q/2)*(n0/S)
datau=q/2
datav=A*pow(np.cosh(y/eps),-alpha)
datan=datan*np.exp(1j*k*x)
datau=datau*np.exp(1j*k*x)
datav=datav*np.exp(1j*k*x)
datan=np.real(datan)
datau=np.real(datau)
datav=np.real(datav)

fig,ax=plt.subplots(figsize=(9,9))
plt.imshow(datan, cmap="coolwarm",extent=[xmin,xmax,ymin,ymax],aspect=xmax/ymax)
plt.clim=(-1,1)
ax.set_xlabel("x/ϵ",size=30,fontproperties=prop)
ax.set_ylabel("y/ϵ",size=30,fontproperties=prop)
ax.set_xticks(labels=np.asarray(np.linspace(float(xmin), float(xmax),7)),ticks=np.asarray(np.linspace(float(xmin), float(xmax),7)),size=25,fontproperties=prop)
ax.set_yticks(labels=np.asarray(np.linspace(float(ymin), float(ymax),7)),ticks=np.asarray(np.linspace(float(ymin), float(ymax),7)),size=25,fontproperties=prop)
ax.set_xticklabels([f"{label:.2f}" for label in np.asarray(np.linspace(float(xmin), float(xmax),7))],fontproperties=prop)
ax.set_yticklabels([f"{label:.2f}" for label in np.asarray(np.linspace(float(ymin), float(ymax),7))],fontproperties=prop)
U=[]
V=[]
umax=0
vmax=0
X, Y = np.meshgrid(np.linspace(xmin, xmax, 20,endpoint=False), np.linspace(ymin, ymax, 20,endpoint=False))
for row in datau[::10]:
    U.append(row[::10])
for row in datav[::10]:
    V.append(row[::10])
U=np.array(U)
V=np.array(V)
plt.rcParams['contour.negative_linestyle'] = 'solid'
plt.contour(x,y,datan,levels=[-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75],colors="white",linewidths=2)
plt.quiver(X, Y, U, V, color='black',pivot="mid",scale=10*np.max(U))
width=np.arctanh(0.95)
plt.plot([xmin*0.99,xmax*0.99],[width,width],color="green",linestyle="dashed",linewidth=2)
plt.plot([xmin*0.99,xmax*0.99],[-width,-width],color="green",linestyle="dashed",linewidth=2)
plt.tight_layout()
plt.savefig("theo_modes/upperyanai.png")
plt.close()
"""
"""datan=[[ini.LowerYanaiMode(x=i,y=j,omega_B=3,n0=1,eps=1,k=1)[0] for j in y] for i in x]
datau=[[ini.LowerYanaiMode(x=i,y=j,omega_B=3,n0=1,eps=1,k=1)[1] for j in y] for i in x]
datav=[[ini.LowerYanaiMode(x=i,y=j,omega_B=3,n0=1,eps=1,k=1)[2] for j in y] for i in x]
datan=transpose_matrix(datan)/np.max(datan)
datau=transpose_matrix(datau)
datav=transpose_matrix(datav)

fig,ax=plt.subplots(figsize=(9,9))
plt.imshow(datan, cmap="coolwarm",extent=[xmin,xmax,ymin,ymax],aspect=xmax/ymax)
plt.clim=(-1,1)
ax.set_xlabel("x/ϵ",size=30,fontproperties=prop)
ax.set_ylabel("y/ϵ",size=30,fontproperties=prop)
ax.set_xticks(labels=np.asarray(np.linspace(float(xmin), float(xmax),7)),ticks=np.asarray(np.linspace(float(xmin), float(xmax),7)),size=25,fontproperties=prop)
ax.set_yticks(labels=np.asarray(np.linspace(float(ymin), float(ymax),7)),ticks=np.asarray(np.linspace(float(ymin), float(ymax),7)),size=25,fontproperties=prop)
ax.set_xticklabels([f"{label:.2f}" for label in np.asarray(np.linspace(float(xmin), float(xmax),7))],fontproperties=prop)
ax.set_yticklabels([f"{label:.2f}" for label in np.asarray(np.linspace(float(ymin), float(ymax),7))],fontproperties=prop)
U=[]
V=[]
umax=0
vmax=0
X, Y = np.meshgrid(np.linspace(xmin, xmax, 20,endpoint=False), np.linspace(ymin, ymax, 20,endpoint=False))
for row in datau[::10]:
    U.append(row[::10])
for row in datav[::10]:
    V.append(row[::10])
U=np.array(U)
V=np.array(V)
plt.rcParams['contour.negative_linestyle'] = 'solid'
plt.contour(x,y,datan,levels=[-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75],colors="white",linewidths=2)
plt.quiver(X, Y, U, V, color='black',pivot="mid",scale=10*np.max(U))
width=np.arctanh(0.95)
plt.plot([xmin*0.99,xmax*0.99],[width,width],color="green",linestyle="dashed",linewidth=2)
plt.plot([xmin*0.99,xmax*0.99],[-width,-width],color="green",linestyle="dashed",linewidth=2)
plt.tight_layout()
plt.savefig("theo_modes/loweryanai.png")
plt.close()"""