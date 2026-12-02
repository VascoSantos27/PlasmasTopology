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

class StateVector:
    def __init__(self, t,n,u,v):
        self.t = t
        self.n = n
        self.u = u
        self.v = v

class Simulation:
    #Constructor
    def __init__(self, directory):
        self.directory = directory
        self.read_var_report()
        self.read_snapshots()

        #Method to transpose the matrices
    def transpose_matrix(self,matrix):
        # Use list comprehension to transpose the matrix
        transposed = [[matrix[row][col] for row in range(len(matrix))] for col in range(len(matrix[0]))]
        
        return transposed
        
    #Method to read var_report
    def read_var_report(self):
        with open(self.directory+"/var_report.txt", 'r') as file:
            lines = file.readlines()
            # Skip the first line and process the rest
            for line in lines[1:]:
                # Remove any leading/trailing whitespace characters (like newlines)
                line = line.strip()
                # Split the line into values using the tab character
                values = line.split('\t')
                # Print the values (or perform any other processing you need)
                #print(values)

        #Extract variables from var_report
        self.xmax=float(values[0])
        self.xmin=float(values[1])
        self.ymax=float(values[2])
        self.ymin=float(values[3])
        self.Lx=float(values[4])
        self.Ly=float(values[5])
        self.Nx=float(values[6])
        self.Ny=float(values[7])
        self.sim_time = float(values[8])
        self.dt = float(values[9])
        self.max_writes = float(values[10])
        self.alpha=float(values[11])
        self.beta=float(values[12])
        self.odd_visc=float(values[13])
        self.xpoints = np.linspace(self.xmin,self.xmax+self.Lx/self.Nx,int(self.Nx))
        self.ypoints = np.linspace(self.ymin,self.ymax+self.Ly/self.Ny,int(self.Ny))

    #Method to read snapshots and obtain the data
    def read_snapshots(self):
        files=["snapshots_s"+str(i)+".h5" for i in range(1,len(os.listdir(self.directory+"/snapshots")))]

        self.data = []
        counter=0
        for file in files:
            try:
                with h5py.File(self.directory+"/snapshots/"+ file, "r") as h5f:
                    print(f"Opening dataset {counter+1} of {len(files)}")
                    """for i in np.linspace(0,self.max_writes):
                        t = self.dt*counter
                        counter+=1
                        n = h5f["tasks"]["density"][i]
                        n=self.transpose_matrix(n)
                        #n=n[::-1]
                        u = h5f["tasks"]["velocity in x"][i]
                        u=self.transpose_matrix(u)
                        v = h5f["tasks"]["velocity in y"][i]
                        v=self.transpose_matrix(v)
                        self.data.append(StateVector(t,n,u,v))"""
                    t = self.dt*counter*self.max_writes
                    counter+=1
                    n = h5f["tasks"]["density"][0]
                    n=self.transpose_matrix(n)
                    #n=n[::-1]
                    u = h5f["tasks"]["velocity in x"][0]
                    u=self.transpose_matrix(u)
                    v = h5f["tasks"]["velocity in y"][0]
                    v=self.transpose_matrix(v)
                    self.data.append(StateVector(t,n,u,v))
            #Error Messages
            except KeyError:
                print(f"Dataset {counter+1} of {len(files)} not found")
            except IOError:
                print(f"Error opening dataset {counter+1} of {len(files)}")
