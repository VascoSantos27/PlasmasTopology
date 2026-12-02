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
import scienceplots
from matplotlib import rcParams
from matplotlib import font_manager as fm
import classes
import data_analysis as da

xs=np.linspace(0,5,100)
#rcParams["font.family"]= "Cambria Math"
path= "cambria-italic.ttf"
prop = fm.FontProperties(fname=path,style='italic',weight="bold",size=30)
plt.rcParams["font.style"]="italic"

"""xmin=0
xmax=5
Lx=abs(xmax-xmin)
ymin=-1
ymax=1
Ly=abs(ymax-ymin)

fig,ax=plt.subplots(figsize=(12,8))
plt.plot(xs,np.sin(xs))
plt.plot(xs,xs/5)
plt.grid(np.array([0,0]),np.array([0,0]))
plt.xlim((xmin-0.01*Lx,xmax+0.01*Lx))
plt.ylim((ymin-0.01*Ly,ymax+0.01*Ly))
plt.xlabel("x/ϵ",size=35,fontstyle='italic',fontproperties=prop)
plt.ylabel("y/ϵ",size=35,style="italic",fontproperties=prop)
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
plt.savefig("plot.png")"""
    #plt.show()

sim=classes.Simulation("simulations_nl/ShockWaves/sim_2025_7_12_17_31_25")
data=da.select_yline(sim,ylim=0.0)[0]
times=[data[i].t for i in range(0,len(data))]
print(times)
xs=da.select_yline(sim,ylim=0.0)[1]
print(len(xs))
ndata=[data[i].n for i in range(0,len(data))]
print(len(ndata[0][0]))

xmin=-15
xmax=15
Lx=abs(xmax-xmin)
ymin=0.0
ymax=0.6
Ly=abs(ymax-ymin)

fig,ax=plt.subplots(figsize=(12,8))
#plt.grid(np.array([0,0]),np.array([0,0]))
plt.plot(xs-1,data[0].n[0],c="blue",linewidth=5)
plt.xlim((xmin-0.01*Lx,xmax+0.01*Lx))
plt.ylim((ymin-0.01*Ly,ymax+0.01*Ly))
plt.title("t=0.0S/ϵ",size=35,fontstyle='italic',fontproperties=prop)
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
plt.savefig("shockwave_large/shockwave_large1.png")
plt.close()

xmin=0
xmax=30
Lx=abs(xmax-xmin)
ymin=0.0
ymax=0.6
Ly=abs(ymax-ymin)

fig,ax=plt.subplots(figsize=(12,8))
#plt.grid(np.array([0,0]),np.array([0,0]))
plt.plot(xs-1,data[16].n[0],c="blue",linewidth=5)
plt.xlim((xmin-0.01*Lx,xmax+0.01*Lx))
plt.ylim((ymin-0.01*Ly,ymax+0.01*Ly))
plt.title("t=16.0S/ϵ",size=35,fontstyle='italic',fontproperties=prop)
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
plt.savefig("shockwave_large/shockwave_large2.png")
plt.close()

xmin=65
xmax=95
Lx=abs(xmax-xmin)
ymin=0.0
ymax=0.6
Ly=abs(ymax-ymin)

fig,ax=plt.subplots(figsize=(12,8))
#plt.grid(np.array([0,0]),np.array([0,0]))
plt.plot(xs-1,data[70].n[0],c="blue",linewidth=5)
plt.xlim((xmin-0.01*Lx,xmax+0.01*Lx))
plt.ylim((ymin-0.01*Ly,ymax+0.01*Ly))
plt.title("t=70.0S/ϵ",size=35,fontstyle='italic',fontproperties=prop)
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
plt.savefig("shockwave_large/shockwave_large3.png")
plt.close()

xmin=-100
xmax=-70
Lx=abs(xmax-xmin)
ymin=0.0
ymax=0.6
Ly=abs(ymax-ymin)

fig,ax=plt.subplots(figsize=(12,8))
#plt.grid(np.array([0,0]),np.array([0,0]))
plt.plot(xs-1,data[98].n[0],c="blue",linewidth=5)
plt.xlim((xmin-0.01*Lx,xmax+0.01*Lx))
plt.ylim((ymin-0.01*Ly,ymax+0.01*Ly))
plt.title("t=98.0S/ϵ",size=35,fontstyle='italic',fontproperties=prop)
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
plt.savefig("shockwave_large/shockwave_large4.png")
plt.close()