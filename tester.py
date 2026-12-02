import numpy as np
import matplotlib.pyplot as plt
import dedalus.public as d3
import logging
import os
import datetime
import time
import h5py
from PIL import Image
import legendre_polys as leg
import init_conds as ini
import classes as cl

#Kelvin Mode
#func=lambda y: ini.KelvinModeInv(x=0,y=y,S=1,omega_B=7,eps=1,k=np.pi/(np.pi),n0=1,A=0.187)[0]
"""func=lambda y: ini.KelvinModeInv(x=0,y=y,S=1,omega_B=3,eps=1,k=np.pi/(np.pi),n0=1,A=0.187)[0]
datan=ini.ReadModeProfileOriginal(path="../modeprofiles/modedata_ω_0.9999999999999986_k_1.0_μ^2_-9.000000000000004.h5")[0]
datan2=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles/modedata_ω_0.9999999999999986_k_1.0_μ^2_-9.000000000000004.h5",k=1.)[0]"""

#Upper Yanai Mode
"""funcn=lambda y: ini.UpperYanaiMode(x=np.pi/2,y=y,S=1,n0=1,omega_B=6,eps=1,A=0.6,k=np.pi/np.pi)[0]
datan=ini.ReadModeProfileOriginal(path="../modeprofiles/modedata_ω_2.165575648778298_k_1.0_μ^2_-5.310282109418455.h5")[0]
funcu=lambda y: ini.UpperYanaiMode(x=np.pi/2,y=y,S=1,n0=1,omega_B=6,eps=1,A=0.7,k=np.pi/np.pi)[1]
datau=ini.ReadModeProfileOriginal(path="../modeprofiles/modedata_ω_2.165575648778298_k_1.0_μ^2_-5.310282109418455.h5")[1]
funcv=lambda y: ini.UpperYanaiMode(x=0,y=y,S=1,n0=1,omega_B=6,eps=1,A=-0.3,k=np.pi/np.pi)[2]
datav=ini.ReadModeProfileOriginal(path="../modeprofiles/modedata_ω_2.165575648778298_k_1.0_μ^2_-5.310282109418455.h5")[2]"""

#Lower Yanai Mode
"""funcn=lambda y: ini.LowerYanaiMode(x=np.pi/2,y=y,S=1,n0=1,omega_B=5,eps=1,A=-0.95,k=np.pi/np.pi)[0]
datan=ini.ReadModeProfileOriginal(path="../modeprofiles/modedata_ω_2.165575648778298_k_1.0_μ^2_-5.310282109418455.h5")[0]
funcu=lambda y: ini.LowerYanaiMode(x=np.pi/2,y=y,S=1,n0=1,omega_B=5,eps=1,A=-1,k=np.pi/np.pi)[1]
datau=ini.ReadModeProfileOriginal(path="../modeprofiles/modedata_ω_2.165575648778298_k_1.0_μ^2_-5.310282109418455.h5")[1]
funcv=lambda y: ini.LowerYanaiMode(x=0,y=y,S=1,n0=1,omega_B=5,eps=1,A=-0.3,k=np.pi/np.pi)[2]
datav=ini.ReadModeProfileOriginal(path="../modeprofiles/modedata_ω_2.165575648778298_k_1.0_μ^2_-5.310282109418455.h5")[2]

fig,ax=plt.subplots(1,1,figsize=(10,10))
zs=np.linspace(-1,1,501)
ys=np.arctanh(zs)
ys2=np.linspace(-np.pi,np.pi,200)
#ys=np.linspace(-np.pi,np.pi,200)
plt.plot(ys,func(ys))
plt.plot(np.arctanh(zs)*1.5,datan*func(0)/max(datan))
plt.plot(ys/2,datan2[len(datan2)//2]*func(0)/max(datan2[len(datan2)//2]))
ax.plot(ys,funcn(ys),label="Theoretical")
ax.plot(np.arctanh(zs),datan,label="Reconstructed, arctanh(z)")
#ax.plot(ys2,datan2[len(datan2)//2],label="Reconstructed, y")
ax.axvline(np.arctanh(0.95),color="green",linestyle="--")
ax.axvline(-np.arctanh(0.95),color="green",linestyle="--")
ax.legend()
plt.show()
plt.close()
fig,ax=plt.subplots(1,1,figsize=(10,10))
zs=np.linspace(-1,1,501)
ys=np.arctanh(zs)
ys2=np.linspace(-np.pi,np.pi,200)
ax.plot(ys,funcu(ys),label="Theoretical")
ax.plot(np.arctanh(zs),datau,label="Reconstructed, arctanh(z)")
ax.legend()
plt.show()
plt.close()
fig,ax=plt.subplots(1,1,figsize=(10,10))
zs=np.linspace(-1,1,501)
ys=np.arctanh(zs)
ys2=np.linspace(-np.pi,np.pi,200)
ax.plot(ys,funcv(ys),label="Theoretical")
ax.plot(np.arctanh(zs),datav,label="Reconstructed, arctanh(z)")
ax.legend()
plt.show()
plt.close()"""

ys=np.linspace(-np.pi,np.pi,200)
xs=np.linspace(-np.pi,np.pi,200)

funcn= ini.KelvinModeInvLobe(x=xs,y=ys,n0=1,omega_B=3,eps=1,A=1,k=np.pi/(np.pi))[0]
funcu= ini.KelvinModeInvLobe(x=xs,y=ys,n0=1,omega_B=3,eps=1,A=1,k=np.pi/(np.pi))[1]
funcv= ini.KelvinModeInvLobe(x=xs,y=ys,n0=1,omega_B=3,eps=1,A=1,k=np.pi/(np.pi))[2]

fig,ax=plt.subplots(1,1,figsize=(10,10))
print(ys)
print(funcn)
plt.imshow(funcn)
#ax.imshow(funcu(xs,ys))
#ax.plot(ys,funcv(ys),label="v")
plt.show()
