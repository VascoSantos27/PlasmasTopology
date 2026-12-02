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

#List of methods that can be used to analyze the simulations

def find_nearest(list, target):
    #Returns the nearest value in a list
    #print(list)
    #print(target)
    return min(list, key=lambda x: np.abs(x - target))

def select_area(sim,xmin,xmax,ymin,ymax):
    #Select the closest corrdinate points to the limits
    xmax_lim=float(find_nearest(sim.xpoints,float(xmax)))
    xmin_lim=float(find_nearest(sim.xpoints,float(xmin)))
    ymax_lim=float(find_nearest(sim.ypoints,float(ymax)))
    ymin_lim=float(find_nearest(sim.ypoints,float(ymin)))
    print("Selected xmax limit at x= "+str(xmax_lim))
    print("Selected xmin limit at x= "+str(xmin_lim))
    print("Selected ymax limit at y= "+str(ymax_lim))
    print("Selected ymin limit at y= "+str(ymin_lim))
    #sim.xpoints=np.asarray(sim.xpoints)
    #sim.ypoints=np.asarray(sim.ypoints)
    xindices=((sim.xpoints<=float(xmax_lim)) & (sim.xpoints>=float(xmin_lim))).nonzero()
    yindices=((sim.ypoints<=float(ymax_lim)) & (sim.ypoints>=float(ymin_lim))).nonzero()
    xindices=xindices[0]
    yindices=yindices[0]
    #print(xindices)
    #print(yindices)

    new_xpoints=sim.xpoints[xindices]
    new_ypoints=sim.ypoints[yindices]
    
    selected_data=[]

    for state in sim.data:
        t=state.t
        n=np.array(state.n)[yindices,:][:,xindices]
        u=np.array(state.u)[yindices,:][:,xindices]
        v=np.array(state.v)[yindices,:][:,xindices]
        selected_data.append(cl.StateVector(t,n,u,v))
        #print(np.asarray(state.n)[yindices])

    return [selected_data,new_xpoints,new_ypoints]

def select_xline(sim,xlim):
    #Reusing the select_area function
    [selected_data,new_xpoints,new_ypoints]=select_area(sim,xlim,xlim,sim.ymin,sim.ymax)

    return [selected_data,new_xpoints,new_ypoints]

def select_yline(sim,ylim):
    #Reusing the select_area function
    [selected_data,new_xpoints,new_ypoints]=select_area(sim,sim.xmin,sim.xmax,ylim,ylim)

    return [selected_data,new_xpoints,new_ypoints]

def fft(sim):

    #Acquire velocity data and time instants 
    tdata=[]
    for state in sim.data:
        tdata.append(state.t)
    udata=[]
    for state in sim.data:
        udata.append(state.u)
    vdata=[]
    for state in sim.data:
        vdata.append(state.v)
    ndata=[]
    for state in sim.data:
        ndata.append(state.n)

    velocity=[]
    for i in range(len(tdata)):
        velocity.append([udata[i],vdata[i]])

    # Assume n(x, y, t) is a 3D array of shape (Nx, Ny, Nt)
    #n_xt = np.load("density_data.npy")  # Load density profile
    n_xt = ndata
    #print(ndata)

    Nx=sim.Nx  # Grid size
    Ny=sim.Ny
    Nt=len(tdata)

    # Compute 3D FFT
    nfft = np.fft.fftn(n_xt)

    # Get frequency (omega) and wavenumber (k) axes
    kx = np.fft.fftfreq(int(Nx),d=sim.Lx/sim.Nx) * (2 * np.pi)  # Normalized wavenumber in x
    ky = np.fft.fftfreq(int(Ny),d=sim.Ly/sim.Ny) * (2 * np.pi)  # Normalized wavenumber in y
    omega = np.fft.fftfreq(int(Nt), d=sim.dt*sim.max_writes) * (2 * np.pi)  # Temporal frequency

    # Shift zero-frequency component to center
    nfft = np.fft.fftshift(nfft)
    kx = np.fft.fftshift(kx)
    ky = np.fft.fftshift(ky)
    omega = np.fft.fftshift(omega)

    return [nfft,kx,ky,omega]
