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
import lin_disprel_solver as ld
logger = logging.getLogger(__name__)

#Constants
alpha=10.0
beta=0
odd_visc=beta/alpha
k=-np.pi/3
kmax=4.0
ks=np.linspace(-kmax,kmax,500)

#Create plot

fig,ax=plt.subplots(figsize=(12,9))
plt.plot(ks,np.sqrt(ks**2+(alpha-odd_visc*ks**2)**2),linewidth=5,color="black",linestyle="dashed")
plt.plot(ks,-np.sqrt(ks**2+(alpha-odd_visc*ks**2)**2),linewidth=5,color="black",linestyle="dashed")
plt.plot(ks,0*ks,linewidth=5,color="black",linestyle="dashed")
plt.plot(ks,ks,color="red",linewidth=2)
plt.plot(ks,ks/2+1/2*np.sqrt(ks**2+4*alpha),color="green",linewidth=2)
plt.plot(ks,ks/2-1/2*np.sqrt(ks**2+4*alpha),color="green",linewidth=2)
plt.axvline(k,color="orange",linewidth=2)
plt.grid()
plt.xlabel("$k \epsilon$",fontsize=20)
plt.ylabel("$\omega \epsilon/S$",fontsize=20)
plt.show()
plt.close()