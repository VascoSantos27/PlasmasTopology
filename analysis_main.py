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

#import siumulation data
#simKelvin=cl.Simulation("simulations/sim_2025_2_28_12_52_14")
simYanai=cl.Simulation("simulations/sim_2025_2_28_15_23_29")

[selected_data,new_xpoints,new_ypoints]=da.select_area(simYanai,-2.,2.,-2.,2.)

fig=plt.subplots(figsize=(10,10))
plt.subplot(1,2,1)
plt.imshow(selected_data[0].n,extent=[new_xpoints[0],new_xpoints[-1],new_ypoints[0],new_ypoints[-1]],aspect=(new_xpoints[-1]-new_xpoints[0])/(new_ypoints[-1]-new_ypoints[0]))
#axs[0].title("Density")
#axs[0].xlabel("x/$\epsilon$")
#axs[0].ylabel("y/$\epsilon$")
plt.colorbar()
plt.subplot(1,2,2)
plt.imshow(simYanai.data[0].n,extent=[simYanai.xmin,simYanai.xmax,simYanai.ymin,simYanai.ymax],aspect=(simYanai.xmax-simYanai.xmin)/(simYanai.ymax-simYanai.ymin))
plt.hlines(2.,simYanai.xmin,simYanai.xmax)
plt.hlines(-2.,simYanai.xmin,simYanai.xmax)
plt.vlines(2.,simYanai.ymin,simYanai.ymax)
plt.vlines(-2.,simYanai.ymin,simYanai.ymax)
#axs[1].title("Density")
#axs[1].xlabel("x/$\epsilon$")
#axs[1].ylabel("y/$\epsilon$")
plt.colorbar()
plt.show()
plt.close()

