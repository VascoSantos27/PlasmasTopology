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
plot_last_file=1
#Plotting options
create_gif=1
jump_to_gif=0
keep_plots=1
frame_interval=1
scale_factor=1
#Plot limit customization
set_custom_limits=0
custom_xmin=-6
custom_xmax=6
custom_ymin=0
custom_ymax=6
#Image aspect ratio
square_aspect_ratio=1
custom_aspect_ratio=0

#Font settings
font_path= "cambria-italic.ttf"
prop = fm.FontProperties(fname=font_path,style='italic',weight="bold",size=30)
plt.rcParams["font.style"]="italic"

#Selecting the simulation directory (in case of choosing a specific one)
if plot_last_file==0:
    directory="simulations_yanai/sim_2025_10_3_18_32_54"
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
    directory = str(get_most_recent_file_from_dir("simulations_yanai"))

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
Lx=float(values[0])
Nx=int(values[1])
stop_sim_time = float(values[2])
max_timestep = float(values[3])
max_writes = float(values[4])
alpha=float(values[5])

xs=np.linspace(0,Lx,Nx)
xmin=0
xmax=Lx
ymin=-1.2*scale_factor
ymax=1.2*scale_factor

files=["snapshots_s"+str(i)+".h5" for i in range(1,len(os.listdir(directory+"/snapshots")))]

counter=0
nmax=0
for file in files:
    try:
        with h5py.File(directory+"/snapshots/"+ file, "r") as h5f:
            print(f"Opening dataset {counter+1} of {len(files)}")
            data = h5f["tasks"]["density"][0]
            fig,ax=plt.subplots(figsize=(12,8))
            #plt.grid(np.array([0,0]),np.array([0,0]))
            plt.plot(xs,data,c="blue",linewidth=5)
            plt.xlim((xmin-0.01*Lx,xmax+0.01*Lx))
            plt.ylim((ymin*1.1,ymax*1.1))
            plt.title("t="+str(round(h5f["scales"]["sim_time"][0],3))+"S/ϵ",size=35,fontstyle='italic',fontproperties=prop)
            plt.xlabel("x/ϵ",size=35,fontstyle='italic',fontproperties=prop)
            plt.ylabel("n/n$_0$",size=35,style="italic",fontproperties=prop)
            ax.set_xticks(labels=np.asarray(np.linspace(float(xmin), float(xmax),6)),ticks=np.asarray(np.linspace(float(xmin), float(xmax),6)),size=30,style='italic',fontproperties=prop)
            ax.set_xticks(labels=[" " for i in range(0,21)],ticks=np.asarray(np.linspace(float(xmin), float(xmax),21)),minor="True")
            ax.set_yticks(labels=np.asarray(np.linspace(float(ymin), float(ymax),6)),ticks=np.asarray(np.linspace(float(ymin), float(ymax),6)),size=30,fontproperties=prop)
            ax.set_yticks(labels=[" " for i in range(0,21)],ticks=np.asarray(np.linspace(float(ymin), float(ymax),21)),minor="True")
            ax.set_xticklabels([f"{label:.2f}" for label in np.asarray(np.linspace(float(xmin), float(xmax),6))],fontproperties=prop,style='italic')
            ax.set_yticklabels([f"{label:.2f}" for label in np.asarray(np.linspace(float(ymin), float(ymax),6))])
            ax.tick_params(direction="in",width=4,which="major")
            ax.tick_params(direction="in",width=2,which="minor")
            for axis in ['top','bottom','left','right']:
                ax.spines[axis].set_linewidth(2)
            plt.tight_layout()
            plt.savefig(directory+"/plots/"+ file + "plot.png")
            plt.close()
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

