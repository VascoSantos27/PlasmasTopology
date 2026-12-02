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

create_gif=1
directory="simulations/sim_27_2_2025_16_19_34"
#directory="/media/vasco/VASCOSANTOS/simulations/UpperYanai"
print("Plotting data from "+str(directory))
plot_velocity_field=1
plot_well_width=1
exp_well=0
gauss_well=0


#Read var_report
with open(directory+"/var_report.txt", 'r') as file:
    lines = file.readlines()
    # Skip the first line and process the rest
    for line in lines[1:]:
        # Remove any leading/trailing whitespace characters (like newlines)
        line = line.strip()
        # Split the line into values using the tab character
        values = line.split('\t')
        # Print the values (or perform any other processing you need)
        #print(values)

xmax=float(values[0])
xmin=float(values[1])
ymax=float(values[2])
ymin=float(values[3])
Lx=float(values[4])
Ly=float(values[5])
Nx=float(values[6])
Ny=float(values[7])
stop_sim_time = float(values[8])
max_timestep = float(values[9])
S=float(values[10])
n0_value=float(values[11])
omega_B=float(values[12])
eps=float(values[13])
odd_visc=float(values[14])

files=["snapshots_s"+str(i)+".h5" for i in range(1,len(os.listdir(directory+"/snapshots")))]
#files = os.listdir(directory+"/snapshots")
#files=sorted(files)

#Method to transpose the matrices
def transpose_matrix(matrix):
    
    # Use list comprehension to transpose the matrix
    transposed = [[matrix[row][col] for row in range(len(matrix))] for col in range(len(matrix[0]))]
    
    return transposed

#Plot creation

counter=0
for file in files:
    try:
        with h5py.File(directory+"/snapshots/"+ file, "r") as h5f:

            #Density map
            print("Keys: %s" % h5f.keys())
            #a_group_key = list(file.keys())[0]
            print("Dataset found !!!")
            data = h5f["tasks"]["density"][0]
            data=transpose_matrix(data)
            data=data[::-1]
            X, Y = np.meshgrid(np.linspace(xmin, xmax, 20,endpoint=False), np.linspace(ymin, ymax, 20,endpoint=False))
            #print(data)
            plt.subplots(figsize=(10,6))
            plt.imshow(data, cmap="bwr",extent=[xmin,xmax,ymin,ymax])
            plt.colorbar()
            plt.title("t= "+str(max_timestep*10*counter))
            plt.xlabel("x",size=18)
            plt.ylabel("y",size=18)

            #Velocity field
            if plot_velocity_field!=0:
                datau = h5f["tasks"]["velocity in x"][0]
                datau = transpose_matrix(datau)
                #print(datau)
                datav = h5f["tasks"]["velocity in y"][0]
                datav = transpose_matrix(datav)
                U=[]
                V=[]
                umax=0
                vmax=0
                for row in datau[::8]:
                    U.append(row[::8])
                    for i in U[-1]:
                        if abs(i)>umax:
                            umax=abs(i)
                for row in datav[::8]:
                    V.append(row[::8])
                    for i in V[-1]:
                        if abs(i)>vmax:
                            vmax=abs(i)
                plt.quiver(X, Y, U, V, color='black',pivot="mid",scale=1e2)

            if (plot_well_width!=0):
                #Add width of the interface
                width=eps*np.arctanh(0.95)
                if (abs(width))<xmax:
                    plt.plot([xmin+0.01,xmax-0.01],[width,width],color="green",linestyle="dashed",linewidth=2)
                    plt.plot([xmin+0.01,xmax-0.01],[-width,-width],color="green",linestyle="dashed",linewidth=2)
                    if exp_well!=0:
                        x = np.linspace(xmin, xmax, 200)
                        y = np.linspace(ymin, ymax, 200)
                        X, Y = np.meshgrid(x, y)
                        Z = omega_B*np.tanh((Y+0.25*np.exp(-X*X/0.005))/eps)
                        plt.rcParams['contour.negative_linestyle'] = 'solid'
                        plt.contour(X,Y,Z,levels=[-0.95*omega_B,0.95*omega_B],colors="yellow")
                    if gauss_well!=0:
                        x = np.linspace(xmin, xmax, 200)
                        y = np.linspace(ymin, ymax, 200)
                        X, Y = np.meshgrid(x, y)
                        Z = omega_B*np.tanh((Y+1*np.exp(-(X**2+(Y-0.15)**2)/(2*0.1**2)))/eps)
                        plt.rcParams['contour.negative_linestyle'] = 'solid'
                        plt.contour(X,Y,Z,levels=[-0.95*omega_B,0.95*omega_B],colors="yellow")

            #Save the plot
            #plt.savefig("test_plots/"+ file + "plot.png")
            plt.tight_layout()
            plt.savefig(directory+"/plots/"+ file + "plot.png")
            plt.close()
            #plt.show()
    except KeyError:
        print("Dataset not found ???")
    except IOError:
        print("Error opening file...")
    counter+=1

if create_gif!=0:
    image_paths=sorted(os.listdir(directory+"/plots"))
    #image_paths=sorted(os.listdir("test_plots"))
    #print(image_paths)
    plot_num=len(image_paths)
    images=[Image.open(directory+"/plots/snapshots_s"+str(i)+".h5plot.png") for i in range(1,len(image_paths))]
    #images=[Image.open("teSst_plots/snapshots_s"+str(i)+".h5plot.png") for i in range(1,len(image_paths))]

    images[0].save(
    directory+"/final_result.gif",
    save_all=True,
    append_images=images[1:],
    duration=2,
    loop=0 # 0 means infinite loop
    )
    print("Simulation GIF created")
