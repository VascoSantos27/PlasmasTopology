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

omega_B=3
eps=1
S=1
n0=1
k=1
alpha=omega_B*eps/S
A=1

x=np.linspace(xmin,xmax,200)
y=np.linspace(ymin,ymax,200)

def transpose_matrix(matrix):
    
    # Use list comprehension to transpose the matrix
    transposed = [[matrix[row][col] for row in range(len(matrix))] for col in range(len(matrix[0]))]
    
    return transposed

# Upper Yanai------------------------------------
"""omegas=ld.disprel_solver(alpha=alpha,m=0,k=k)
w=np.max(omegas)

def func(x,y):
    q=1j*((2*A*omega_B)/(w-S*k))*pow(np.cosh(y/eps),-alpha)*np.tanh(y/eps)
    n=(q/2)*(n0/S)
    u=q/2
    v=A*pow(np.cosh(y/eps),-alpha)
    #print("test")

    n=n*np.exp(1j*k*x)
    u=u*np.exp(1j*k*x)
    v=v*np.exp(1j*k*x)

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]

    return sol
name="interface_upperyanai_theo"
"""
#Lower Yanai------------------------------------
"""omegas=ld.disprel_solver(alpha=alpha,m=0,k=k)
w=np.min(omegas)

def func(x,y):
    q=1j*((2*A*omega_B)/(w-S*k))*pow(np.cosh(y/eps),-alpha)*np.tanh(y/eps)
    n=(q/2)*(n0/S)
    u=q/2
    v=A*pow(np.cosh(y/eps),-alpha)
    #print("test")

    n=n*np.exp(1j*k*x)
    u=u*np.exp(1j*k*x)
    v=v*np.exp(1j*k*x)

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]

    return sol
name="interface_loweryanai_theo"
"""

#Rossby Mode------------------------------------
"""l=3
m=1
mu=np.sqrt((l-m)**2)
omegas=ld.disprel_solver(alpha=alpha,m=1,k=k)
omegas=np.sort(omegas)
w=omegas[1]
print(w)
alpha=omega_B*eps/S
def func(x,y):
    z=np.tanh(y/eps)
    
    derivLegendre=((np.cosh(y/eps)**(-2))/(eps*(z**2-1)))*(-1*(l+1)*z*leg.LegendreP(z,l,mu)+(l-mu+1)*leg.LegendreP(z,l+1,mu))

    q=(-1j*S*A/(w-S*k))*(derivLegendre-(omega_B*z/S)*leg.LegendreP(z,l,mu))
    r=(-1j*S*A/(w+S*k))*(derivLegendre+(omega_B*z/S)*leg.LegendreP(z,l,mu))
    u=(q-r)/2
    n=(n0/(2*S))*(q+r)
    v=A*leg.LegendreP(z,l,mu)

    n=n*np.exp(1j*k*x)
    u=u*np.exp(1j*k*x)
    v=v*np.exp(1j*k*x)

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]

    return sol
name="interface_rossby31_theo2"
"""
#Upper Poincaré Mode------------------------------------
"""l=3
m=1
mu=np.sqrt((l-m)**2)
omegas=ld.disprel_solver(alpha=alpha,m=1,k=k)
omegas=np.sort(omegas)
w=omegas[2]
print(w)
alpha=omega_B*eps/S
def func(x,y):
    z=np.tanh(y/eps)
    
    derivLegendre=((np.cosh(y/eps)**(-2))/(eps*(z**2-1)))*(-1*(l+1)*z*leg.LegendreP(z,l,mu)+(l-mu+1)*leg.LegendreP(z,l+1,mu))

    q=(-1j*S*A/(w-S*k))*(derivLegendre-(omega_B*z/S)*leg.LegendreP(z,l,mu))
    r=(-1j*S*A/(w+S*k))*(derivLegendre+(omega_B*z/S)*leg.LegendreP(z,l,mu))
    u=(q-r)/2
    n=(n0/(2*S))*(q+r)
    v=A*leg.LegendreP(z,l,mu)

    n=n*np.exp(1j*k*x)
    u=u*np.exp(1j*k*x)
    v=v*np.exp(1j*k*x)

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]

    return sol
name="interface_upperpoincare31_theo2"
"""
#Lower Poincaré Mode------------------------------------
l=3
m=1
mu=np.sqrt((l-m)**2)
omegas=ld.disprel_solver(alpha=alpha,m=1,k=k)
omegas=np.sort(omegas)
w=omegas[0]
print(w)
alpha=omega_B*eps/S
def func(x,y):
    z=np.tanh(y/eps)
    
    derivLegendre=((np.cosh(y/eps)**(-2))/(eps*(z**2-1)))*(-1*(l+1)*z*leg.LegendreP(z,l,mu)+(l-mu+1)*leg.LegendreP(z,l+1,mu))

    q=(-1j*S*A/(w-S*k))*(derivLegendre-(omega_B*z/S)*leg.LegendreP(z,l,mu))
    r=(-1j*S*A/(w+S*k))*(derivLegendre+(omega_B*z/S)*leg.LegendreP(z,l,mu))
    u=(q-r)/2
    n=(n0/(2*S))*(q+r)
    v=A*leg.LegendreP(z,l,mu)

    n=n*np.exp(1j*k*x)
    u=u*np.exp(1j*k*x)
    v=v*np.exp(1j*k*x)

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]

    return sol
name="interface_lowerpoincare31_theo2"

datan=[[func(x=i,y=j)[0] for j in y] for i in x]
datau=[[func(x=i,y=j)[1] for j in y] for i in x]
datav=[[func(x=i,y=j)[2] for j in y] for i in x]

datan=transpose_matrix(datan)/np.max(datan)
datau=transpose_matrix(datau)/np.max(datau)
datav=transpose_matrix(datav)/np.max(datav)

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
plt.savefig("theo_modes/"+name+".png")
plt.close()