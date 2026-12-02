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

#File selection
nl_repository=1
plot_last_file=0
#Plotting options
create_gif=1
jump_to_gif=0
keep_plots=1
frame_interval=1
#Velocity field options
plot_velocity_field=1
arrow_scale=1e-2
#Potential well options
plot_well_width=10
plot_only_upper_line=0
exp_well=0
gauss_well=0
fermi_well=0
#Plot limit customization
set_custom_limits=0
custom_xmin=-6
custom_xmax=6
custom_ymin=0
custom_ymax=6
#Plot scale customization
add_colorbar=0
fix_scale=1
scale_max=1
scale_min=-1
#Image aspect ratio
square_aspect_ratio=1
custom_aspect_ratio=0

#Font settings
font_path= "cambria-italic.ttf"
prop = fm.FontProperties(fname=font_path,style='italic',weight="bold",size=30)
plt.rcParams["font.style"]="italic"

#Colormap settings
if fix_scale!=0 and scale_max==1 and scale_min==0:
    colormap="Blues_r"
else:
    colormap="coolwarm"
    #colormap="bwr"

#Selecting the simulation directory (in case of choosing a specific one)
if plot_last_file==0:
    if nl_repository==0:
        directory="simulations/ShearFlow_shit/sim_2025_10_19_1_12_0"
    else:
        directory="simulations_nl/ShearFlow_shit/sim_2025_10_19_1_12_0"
    #directory="/media/vasco/VASCOSANTOS/simulations/UpperYanai"
else:
    def get_most_recent_file_from_dir(directory):
        # Regular expression to match and extract timestamps from filenames
        pattern = re.compile(r"sim_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)")
        # List all files in the directory
        file_list = [f for f in os.listdir(directory) if pattern.match(f)]
        if not file_list:
            return None  # No matching files found
        # Function to extract timestamp from a filename
        def extract_timestamp(filename):
            match = pattern.search(filename)
            if match:
                return tuple(map(int, match.groups()))  # Convert all to integers
            return (0, 0, 0, 0, 0, 0)  # Default for unmatched filenames
        # Sort files by extracted timestamp
        sorted_files = sorted(file_list, key=extract_timestamp)
        return os.path.join(directory, sorted_files[-1]) if sorted_files else None
    if nl_repository==0:
        directory = str(get_most_recent_file_from_dir("simulations"))
    else:
        directory = str(get_most_recent_file_from_dir("simulations_nl"))

print("Plotting data from "+str(directory))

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

#Extract variables from var_report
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
max_writes = float(values[10])
alpha=float(values[11])
beta=float(values[12])
odd_visc=float(values[13])

files=["snapshots_s"+str(i)+".h5" for i in range(1,len(os.listdir(directory+"/snapshots")))]

#Method to transpose the matrices
def transpose_matrix(matrix):
    
    # Use list comprehension to transpose the matrix
    transposed = [[matrix[row][col] for row in range(len(matrix))] for col in range(len(matrix[0]))]
    
    return transposed

#Plot creation
if jump_to_gif==0:
    counter=0
    nmax=0
    for file in files:
        try:
            with h5py.File(directory+"/snapshots/"+ file, "r") as h5f:

                #Density map
                #print("Keys: %s" % h5f.keys())
                print(f"Opening dataset {counter+1} of {len(files)}")
                data = h5f["tasks"]["density"][0]
                data=transpose_matrix(data)
                data=data[::-1]
                time_instant= h5f["scales"]["sim_time"][0]
                if counter==0: #filter max value of density for normalization
                    nmax=np.max(data)
                    #print(nmax)
                data=data/nmax
                X, Y = np.meshgrid(np.linspace(xmin, xmax, 50,endpoint=False), np.linspace(ymin, ymax, 50,endpoint=False))
                #print(data)
                if square_aspect_ratio!=0:
                    fig,ax=plt.subplots(figsize=(9,9))
                    plt.imshow(data, cmap=colormap,extent=[xmin,xmax,ymin,ymax],aspect=xmax/ymax)
                else:
                    plt.subplots(figsize=(9,9*ymax/xmax*custom_aspect_ratio))
                    plt.imshow(data, cmap=colormap,extent=[xmin,xmax,ymin,ymax],aspect=xmax/ymax)
                if add_colorbar!=0:
                    cbar=plt.colorbar()
                    cbar.ax.set_title('$n/n_{max}$',fontsize=20)
                if fix_scale!=0:
                    plt.clim(scale_min,scale_max)
                plt.title("t= "+str(round(time_instant,3))+" S/ϵ",fontsize=30,fontproperties=prop)
                ax.set_xlabel("x/ϵ",size=30,fontproperties=prop)
                ax.set_ylabel("y/ϵ",size=30,fontproperties=prop)
                ax.set_xticks(labels=np.asarray(np.round(np.linspace(float(xmin), float(xmax),7),0)),ticks=np.asarray(np.round(np.linspace(float(xmin), float(xmax),7),0)),size=25,fontproperties=prop)
                ax.set_xticks(labels=[" " for i in range(0,31)],ticks=np.asarray(np.linspace(float(xmin), float(xmax),31)),minor="True")
                ax.set_yticks(labels=np.asarray(np.linspace(float(xmin), float(xmax),7)),ticks=np.asarray(np.linspace(float(ymin), float(ymax),7)),size=25,fontproperties=prop)
                ax.set_yticks(labels=[" " for i in range(0,31)],ticks=np.asarray(np.linspace(float(ymin), float(ymax),31)),minor="True")
                ax.set_xticklabels([f"{label:.0f}" for label in np.asarray(np.linspace(float(xmin), float(xmax),7))],fontproperties=prop)
                ax.set_yticklabels([f"{label:.0f}" for label in np.asarray(np.linspace(float(ymin), float(ymax),7))],fontproperties=prop)
                #Velocity field
                if plot_velocity_field!=0:
                    datau = h5f["tasks"]["velocity in x"][0]
                    datau = transpose_matrix(datau)
                    #print(datau)
                    datav = h5f["tasks"]["velocity in y"][0]
                    datav = transpose_matrix(datav)
                    U=[]
                    V=[]
                    if counter==0: #filter max value of density for normalization
                        umax=np.max(datau)
                    #umax=0
                    #vmax=0
                    for row in datau[::4]:
                        U.append(row[::4])
                        #for i in U[-1]:
                            #if abs(i)>umax:
                                #umax=abs(i)
                    for row in datav[::4]:
                        V.append(row[::4])
                        #for i in V[-1]:
                            #if abs(i)>vmax:
                                #vmax=abs(i)
                    """r = np.power(np.add(np.power(U,2), np.power(V,2)),0.5)
                    UMAX=U/U*umax
                    VMAX=V/V*vmax"""
                    plt.quiver(X, Y, U, V, color='black',pivot="mid",scale=arrow_scale)

                if (plot_well_width!=0):
                    #Add width of the interface
                    if fermi_well==0:
                        width=np.arctanh(0.95)
                        if (abs(width))<xmax and plot_only_upper_line==0:
                            plt.plot([xmin*0.99,xmax*0.99],[width,width],color="green",linestyle="dashed",linewidth=2)
                            plt.plot([xmin*0.99,xmax*0.99],[-width,-width],color="green",linestyle="dashed",linewidth=2)
                            if exp_well!=0:
                                x = np.linspace(xmin, xmax, 400)
                                y = np.linspace(ymin, ymax, 400)
                                X, Y = np.meshgrid(x, y)
                                Z = alpha*np.tanh((Y+1*np.exp(-X*X/0.1)))
                                plt.rcParams['contour.negative_linestyle'] = 'solid'
                                plt.contour(X,Y,Z,levels=[-0.95*alpha,0.95*alpha],colors="yellow")
                            if gauss_well!=0:
                                x = np.linspace(xmin, xmax, 200)
                                y = np.linspace(ymin, ymax, 200)
                                X, Y = np.meshgrid(x, y)
                                Z = alpha*np.tanh((Y+1*np.exp(-(X**2+(Y-0.15)**2)/(2*0.1**2))))
                                plt.rcParams['contour.negative_linestyle'] = 'solid'
                                plt.contour(X,Y,Z,levels=[-0.95*alpha,0.95*alpha],colors="yellow")
                        elif (abs(width))<xmax and plot_only_upper_line!=0:
                            plt.plot([xmin+0.01,xmax-0.01],[width,width],color="green",linestyle="dashed",linewidth=2)
                            if exp_well!=0:
                                x = np.linspace(xmin, xmax, 400)
                                y = np.linspace(ymin, ymax, 200)
                                X, Y = np.meshgrid(x, y)
                                Z = alpha*np.tanh((Y+0.25*np.exp(-X*X/0.005)))
                                plt.rcParams['contour.negative_linestyle'] = 'solid'
                                plt.contour(X,Y,Z,levels=[0.95*alpha],colors="yellow")
                            if gauss_well!=0:
                                x = np.linspace(xmin, xmax, 200)
                                y = np.linspace(ymin, ymax, 200)
                                X, Y = np.meshgrid(x, y)
                                Z = alpha*np.tanh((Y+1*np.exp(-(X**2+(Y-0.15)**2)/(2*0.1**2))))
                                plt.rcParams['contour.negative_linestyle'] = 'solid'
                                plt.contour(X,Y,Z,levels=[0.95*alpha],colors="yellow")
                    else:
                        width=np.log(19)
                        if (abs(width))<xmax:
                            plt.plot([xmin*0.99,xmax*0.99],[width,width],color="green",linestyle="dashed",linewidth=2)
                            plt.plot([xmin*0.99,xmax*0.99],[-width,-width],color="green",linestyle="dashed",linewidth=2)

                if set_custom_limits!=0:
                    plt.imshow(data, cmap="bwr",extent=[xmin,xmax,ymin,ymax],aspect=(custom_xmax-custom_xmin)/(custom_ymax-custom_ymin))
                    plt.xlim(custom_xmin,custom_xmax)
                    plt.ylim(custom_ymin,custom_ymax)
                    plt.xticks(np.asarray(np.linspace(float(custom_xmin), float(custom_xmax),7)),fontsize=10)
                    plt.yticks(np.asarray(np.linspace(float(custom_ymin), float(custom_ymax),7)),fontsize=10)

                #Save the plot
                width=np.arctanh(0.95)
                plt.plot([xmin*0.99,xmax*0.99],[width,width],color="green",linestyle="dashed",linewidth=2)
                plt.plot([xmin*0.99,xmax*0.99],[-width,-width],color="green",linestyle="dashed",linewidth=2)
                ax.tick_params(right=True, left=True, top=True, bottom=True, direction="in",width=4,length=9,pad=10,which="major")
                ax.tick_params(right=True, left=True, top=True, bottom=True,direction="in",width=2,length=7,pad=10,which="minor")
                for axis in ['top','bottom','left','right']:
                    ax.spines[axis].set_linewidth(5)
                plt.tight_layout()
                plt.savefig(directory+"/plots/"+ file + "plot.png")
                plt.close()
                #plt.show()
        except KeyError:
            print(f"Dataset {counter+1} of {len(files)} found")
        except IOError:
            print(f"Error opening dataset {counter+1} of {len(files)}")
        counter+=1

if create_gif!=0:
    image_paths=sorted(os.listdir(directory+"/plots"))
    plot_num=len(image_paths)
    images=[Image.open(directory+"/plots/snapshots_s"+str(i)+".h5plot.png") for i in range(1,len(image_paths),frame_interval)]
    images = [img.convert("P", palette=Image.ADAPTIVE) for img in images]
    images = [img.convert("P", palette=Image.ADAPTIVE, colors=256, dither=Image.NONE) for img in images]

    images[0].save(
    directory+"/final_result.gif",
    save_all=True,
    append_images=images[1:],
    duration=2,
    loop=0, # 0 means infinite loop
    optimize=False,
    pallete=0
    )
    print("Simulation GIF created")

if keep_plots==0:
    shutil.rmtree(directory+"/plots")
    os.mkdir(directory+"/plots")