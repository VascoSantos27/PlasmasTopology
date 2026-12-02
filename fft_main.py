import numpy as np
import matplotlib.pyplot as plt
import dedalus.public as d3
import logging
import os
import datetime
import time
import h5py
import shutil
from PIL import Image
import classes as cl
import data_analysis as da
import scipy.signal as sig

simKelvin=cl.Simulation("simulations/sim_2025_3_18_15_5_5")

[nfft,kx,ky,omega]=da.fft(simKelvin)

"""print(len(vel_fft[0,:,:,:]))
print(len(vel_fft[0,0,:,:]))
print(len(vel_fft[0,0,0,:]))

print(abs(vel_fft[0,0,:,:])**2)
for line in vel_fft[0,0]:
    print(len(line))
for line in vel_fft[0]:
    print(len(line))
#print(vel_fft[0,0].shape)
#print(vel_fft.shape)
print(np.real(vel_fft[0,0]).shape)
data=np.abs(vel_fft[90,0])**2
#print(data.shape)"
"""
print(nfft.shape)
#print(kx[-1])
#print(omega[-1])
fig,ax=plt.subplots(figsize=(10,10))
plt.imshow(np.abs(nfft[10])**2,norm="log",cmap="bwr",extent=[kx[0],kx[-1],omega[0],omega[-1]],aspect=(kx[-1]-kx[0])/(omega[-1]-omega[0]))
plt.plot(kx,kx,color="black",linestyle="-")
plt.xlabel("$kx\epsilon$")
plt.clim((1e3,1e6))
plt.ylabel("$\omega\epsilon/S$")
plt.xlim(kx[0],kx[-1])
plt.ylim(omega[0],omega[-1])
plt.vlines(5.23,omega[0],omega[-1],color="black",linestyle="--")
plt.hlines(0,kx[0],kx[-1],color="black",linestyle="--")
plt.colorbar()
plt.show()
plt.close()
