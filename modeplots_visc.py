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
import legendre_polys as leg
import init_conds as ini
import lin_disprel_solver as ld
import hypergeom_series as hyp
import scipy

#Font settings
font_path= "cambria-italic.ttf"
prop = fm.FontProperties(fname=font_path,style='italic',weight="bold",size=30)
plt.rcParams["font.style"]="italic"
boxprops = dict(facecolor='white', alpha=1.0,edgecolor='black',linewidth=3)

omega_B=3
odd=0.2
eps=1
S=1
n0=1
k=np.sqrt(omega_B/odd)-0.0000001
alpha=omega_B*eps/S
A=1

xmax=np.pi/(k)
xmin=-xmax
ymax=6
ymin=-ymax


x=np.linspace(xmin,xmax,200)
y=np.linspace(ymin,ymax,200)

def transpose_matrix(matrix):
    
    # Use list comprehension to transpose the matrix
    transposed = [[matrix[row][col] for row in range(len(matrix))] for col in range(len(matrix[0]))]
    
    return transposed

#Kelvin Mode------------------------------------
"""lamb_plus=(S*eps+np.sqrt(S**2+4*odd*(odd*k**2-omega_B)+0j))/(2*odd)
lamb_minus=(S*eps-np.sqrt(S**2+4*odd*(odd*k**2-omega_B)+0j))/(2*odd)
def func(x,y):

    z=(1/np.cosh(y/eps))**2

    q_plus=A*((z)**(lamb_plus*eps/2))*scipy.special.hyp2f1(float((eps*lamb_plus)/2), float((eps*lamb_plus+1)/2), float((eps*S)/(2*odd)+1/2), complex(1-z))
    q_minus=A*((z)**(lamb_minus*eps/2))*scipy.special.hyp2f1(float((eps*lamb_minus)/2), float((eps*lamb_minus+1)/2), float((eps*S)/(2*odd)+1/2), complex(1-z))
    u=0.5*(q_plus+q_minus)
    n=n0/S*u
    v=0

    n=n*np.exp(1j*k*x)
    u=u*np.exp(1j*k*x)
    v=v*np.exp(1j*k*x)

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]

    return sol
name="viscous_kelvin_theo2"
"""

#Upper Yanai Mode------------------------------------
"""
lamb_plus=(S+np.sqrt(S**2-4*odd*(omega_B-odd*k**2)+0j))/(2*odd)
lamb_minus=(S-np.sqrt(S**2-4*odd*(omega_B-odd*k**2)+0j))/(2*odd)
omega=(S*k/2)+(S/2)*np.sqrt(k**2+4*((omega_B-odd*k**2)/(S*eps+odd))+0j)

def func(x,y):
    z=(1/np.cosh(y/eps))**2

    a_plus=A*(z**(lamb_plus*eps/2))*scipy.special.hyp2f1(float((eps*lamb_plus)/2),float((eps*lamb_plus+1)/2),float((eps*S)/(2*odd)+1/2),complex(np.tanh(y/eps)**2))
    a_minus=A*(z**(lamb_minus*eps/2))*scipy.special.hyp2f1(float((eps*lamb_minus)/2),float((eps*lamb_minus+1)/2),float((eps*S)/(2*odd)+1/2),complex(np.tanh(y/eps)**2))
    v=(a_plus+a_minus)

    f0_plus=scipy.special.hyp2f1(float((eps*lamb_plus)/2),float((eps*lamb_plus+1)/2),float((eps*S)/(2*odd)+1/2),complex(np.tanh(y/eps)**2))
    f1_plus=scipy.special.hyp2f1(float((eps*lamb_plus)/2+1),float((eps*lamb_plus+1)/2+1),float((eps*S)/(2*odd)+1/2+1),complex(np.tanh(y/eps)**2))
    f2_plus=scipy.special.hyp2f1(float((eps*lamb_plus)/2+2),float((eps*lamb_plus+1)/2+2),float((eps*S)/(2*odd)+1/2+2),complex(np.tanh(y/eps)**2))
    q0_plus=(eps*(odd*k**2-omega_B-S*lamb_plus)+odd*lamb_plus*(z+eps*lamb_plus*(-np.tanh(y/eps)**2)))*f0_plus
    q1_plus=-((z*odd*lamb_plus*(1+lamb_plus*eps))/(S*eps+odd))*(-S*eps+odd*(-2+3*z+2*eps*lamb_plus*(-np.tanh(y/eps)**2)))*f1_plus
    q2_plus=-((np.tanh(y/eps)**2)*(z**2)*(odd**3)*lamb_plus*(1+lamb_plus*eps)*(2+lamb_plus*eps)*(3+lamb_plus*eps)/((S*eps+3*odd)*(S*eps+odd)))*f2_plus
    q_plus=((-1j*np.tanh(y/eps)*z**(lamb_plus*eps/2))/(eps*(omega-S*k)))*(q0_plus+q1_plus+q2_plus)

    f0_minus=scipy.special.hyp2f1(float((eps*lamb_minus)/2),float((eps*lamb_minus+1)/2),float((eps*S)/(2*odd)+1/2),complex(np.tanh(y/eps)**2))
    f1_minus=scipy.special.hyp2f1(float((eps*lamb_minus)/2+1),float((eps*lamb_minus+1)/2+1),float((eps*S)/(2*odd)+1/2+1),complex(np.tanh(y/eps)**2))
    f2_minus=scipy.special.hyp2f1(float((eps*lamb_minus)/2+2),float((eps*lamb_minus+1)/2+2),float((eps*S)/(2*odd)+1/2+2),complex(np.tanh(y/eps)**2))
    q0_minus=(eps*(odd*k**2-omega_B-S*lamb_minus)+odd*lamb_minus*(z+eps*lamb_minus*(-np.tanh(y/eps)**2)))*f0_minus
    q1_minus=-((z*odd*lamb_minus*(1+lamb_minus*eps))/(S*eps+odd))*(-S*eps+odd*(-2+3*z+2*eps*lamb_minus*(-np.tanh(y/eps)**2)))*f1_minus
    q2_minus=-((np.tanh(y/eps)**2)*(z**2)*(odd**3)*lamb_minus*(1+lamb_minus*eps)*(2+lamb_minus*eps)*(3+lamb_minus*eps)/((S*eps+3*odd)*(S*eps+odd)))*f2_minus
    q_minus=((-1j*np.tanh(y/eps)*z**(lamb_minus*eps/2))/(eps*(omega-S*k)))*(q0_minus+q1_minus+q2_minus)

    u=(q_plus+q_minus)
    n=n0/S*u

    n=n*np.exp(1j*k*x)
    u=u*np.exp(1j*k*x)
    v=v*np.exp(1j*k*x)

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]

    return sol
name="viscous_upperyanai_theo2"
"""
#Lower Yanai Mode------------------------------------
"""
lamb_plus=(S+np.sqrt(S**2-4*odd*(omega_B-odd*k**2)+0j))/(2*odd)
lamb_minus=(S-np.sqrt(S**2-4*odd*(omega_B-odd*k**2)+0j))/(2*odd)
omega=(S*k/2)-(S/2)*np.sqrt(k**2+4*((omega_B-odd*k**2)/(S*eps+odd))+0j)

def func(x,y):
    z=(1/np.cosh(y/eps))**2

    a_plus=A*(z**(lamb_plus*eps/2))*hyp.Hypergeometric2F1(a=(eps*lamb_plus)/2,b=(eps*lamb_plus+1)/2,c=(eps*S)/(2*odd)+1/2,z=np.tanh(y/eps)**2,n=2)
    a_minus=A*(z**(lamb_minus*eps/2))*hyp.Hypergeometric2F1(a=(eps*lamb_minus)/2,b=(eps*lamb_minus+1)/2,c=(eps*S)/(2*odd)+1/2,z=np.tanh(y/eps)**2,n=2)
    v=(a_plus+a_minus)

    f0_plus=hyp.Hypergeometric2F1(a=(eps*lamb_plus)/2,b=(eps*lamb_plus+1)/2,c=(eps*S)/(2*odd)+1/2,z=np.tanh(y/eps)**2,n=2)
    f1_plus=hyp.Hypergeometric2F1(a=(eps*lamb_plus)/2+1,b=(eps*lamb_plus+1)/2+1,c=(eps*S)/(2*odd)+1/2+1,z=np.tanh(y/eps)**2,n=2)
    f2_plus=hyp.Hypergeometric2F1(a=(eps*lamb_plus)/2+2,b=(eps*lamb_plus+1)/2+2,c=(eps*S)/(2*odd)+1/2+2,z=np.tanh(y/eps)**2,n=2)
    q0_plus=(eps*(odd*k**2-omega_B-S*lamb_plus)+odd*lamb_plus*(z+eps*lamb_plus*(-np.tanh(y/eps)**2)))*f0_plus
    q1_plus=-((z*odd*lamb_plus*(1+lamb_plus*eps))/(S*eps+odd))*(-S*eps+odd*(-2+3*z+2*eps*lamb_plus*(-np.tanh(y/eps)**2)))*f1_plus
    q2_plus=-((np.tanh(y/eps)**2)*(z**2)*(odd**3)*lamb_plus*(1+lamb_plus*eps)*(2+lamb_plus*eps)*(3+lamb_plus*eps)/((S*eps+3*odd)*(S*eps+odd)))*f2_plus
    q_plus=((-1j*np.tanh(y/eps)*z**(lamb_plus*eps/2))/(eps*(omega-S*k)))*(q0_plus+q1_plus+q2_plus)

    f0_minus=hyp.Hypergeometric2F1(a=(eps*lamb_minus)/2,b=(eps*lamb_minus+1)/2,c=(eps*S)/(2*odd)+1/2,z=np.tanh(y/eps)**2,n=2)
    f1_minus=hyp.Hypergeometric2F1(a=(eps*lamb_minus)/2+1,b=(eps*lamb_minus+1)/2+1,c=(eps*S)/(2*odd)+1/2+1,z=np.tanh(y/eps)**2,n=2)
    f2_minus=hyp.Hypergeometric2F1(a=(eps*lamb_minus)/2+2,b=(eps*lamb_minus+1)/2+2,c=(eps*S)/(2*odd)+1/2+2,z=np.tanh(y/eps)**2,n=2)
    q0_minus=(eps*(odd*k**2-omega_B-S*lamb_minus)+odd*lamb_minus*(z+eps*lamb_minus*(-np.tanh(y/eps)**2)))*f0_minus
    q1_minus=-((z*odd*lamb_minus*(1+lamb_minus*eps))/(S*eps+odd))*(-S*eps+odd*(-2+3*z+2*eps*lamb_minus*(-np.tanh(y/eps)**2)))*f1_minus
    q2_minus=-((np.tanh(y/eps)**2)*(z**2)*(odd**3)*lamb_minus*(1+lamb_minus*eps)*(2+lamb_minus*eps)*(3+lamb_minus*eps)/((S*eps+3*odd)*(S*eps+odd)))*f2_minus
    q_minus=((-1j*np.tanh(y/eps)*z**(lamb_minus*eps/2))/(eps*(omega-S*k)))*(q0_minus+q1_minus+q2_minus)

    u=(q_plus+q_minus)
    n=n0/S*u

    n=n*np.exp(1j*k*x)
    u=u*np.exp(1j*k*x)
    v=v*np.exp(1j*k*x)

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]

    return sol
name="viscous_loweryanai_theo2"
"""
#Anti-Kelvin Mode------------------------------------
"""def func(x,y):
    z=(1/np.cosh(y/eps))**2

    kappa_plus=-S/(2*odd)+(1/(2*odd))*np.sqrt(S**2+4*odd*(odd*k**2-omega_B))
    kappa_minus=-S/(2*odd)-(1/(2*odd))*np.sqrt(S**2+4*odd*(odd*k**2-omega_B))

    A1=A*(z**(kappa_plus*eps/2))*scipy.special.hyp2f1(float((eps*kappa_plus)/2),float((eps*kappa_plus+1)/2),float((eps*S)/(2*odd)+kappa_plus*eps+1),complex(z))
    A2=A*(z**(-S*eps/(2*odd)-kappa_minus*eps/2))*scipy.special.hyp2f1(float((-S*eps/(odd)-eps*kappa_minus)/2),float((-S*eps/(odd)-eps*kappa_minus)/2+0.5),float(1-(eps*S)/(2*odd)-kappa_minus*eps),complex(z))

    r=A1+A2

    u=-r
    n=n0/S*r
    v=0

    n=n*np.exp(1j*k*x)
    u=u*np.exp(1j*k*x)
    v=v*np.exp(1j*k*x)

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]

    return sol
name="viscous_antikelvin_theo2"
"""
#Anti-Yanai Mode--------------------------------------
#kappa roots
kappa_plus=-S/(2*odd)+(1/(2*odd))*np.sqrt(S**2+4*odd*(odd*k**2-omega_B))
kappa_minus=-S/(2*odd)-(1/(2*odd))*np.sqrt(S**2+4*odd*(odd*k**2-omega_B))

#dispersion relation
omega=-S*k/2-(S/2)*np.sqrt(k**2-4*(omega_B-odd*k**2)/(S*eps-odd))
def func(x,y):
    z=(1/np.cosh(y/eps))**2

    #transverse velocity
    A1=A*(z**(kappa_plus*eps/2))*hyp.Hypergeometric2F1(a=(eps*kappa_plus)/2,b=(eps*kappa_plus+1)/2,c=(eps*S)/(2*odd)+kappa_plus*eps+1,z=z,n=10)
    A2=A*(z**(-S*eps/(2*odd)-kappa_minus*eps/2))*hyp.Hypergeometric2F1(a=(-S*eps/(odd)-eps*kappa_minus)/2,b=(-S*eps/(odd)-eps*kappa_minus)/2+0.5,c=1-(eps*S)/(2*odd)-kappa_minus*eps,z=z,n=10)
    v=-(A1+A2)

    #density/longitudinal velocity (r+)
    g0=hyp.Hypergeometric2F1(a=(eps*kappa_plus)/2,b=(eps*kappa_plus+1)/2,c=(eps*S)/(2*odd)+kappa_plus*eps+1,z=z,n=10)
    g1=hyp.Hypergeometric2F1(a=(eps*kappa_plus)/2+1,b=(eps*kappa_plus+1)/2+1,c=(eps*S)/(2*odd)+kappa_plus*eps+1+1,z=z,n=10)
    g2=hyp.Hypergeometric2F1(a=(eps*kappa_plus)/2+2,b=(eps*kappa_plus+1)/2+2,c=(eps*S)/(2*odd)+kappa_plus*eps+1+2,z=z,n=10)

    r0_plus=(eps*(odd*kappa_plus**2+omega_B-odd*k**2-S*kappa_plus)-odd*kappa_plus*(1+eps)*z)*g0
    r1_plus=-((z*odd*kappa_plus*(1+kappa_plus*eps))/(S*eps+2*odd*(1+kappa_plus*eps)))*(S*eps+odd*(3*z+2*z*kappa_plus*(z-1)-2))*g1
    r2_plus=((((1-z)*z**2*odd**3*kappa_plus)/(S*eps+2*odd*(2+kappa_plus*eps)))*(((1+kappa_plus*eps)*(2+kappa_plus*eps)*(3+kappa_plus*eps))/(S*eps+2*odd*(kappa_plus*eps+odd))))*g2
    r_plus=(-1j*np.tanh(y/eps)*z**(kappa_plus*eps/2))*(r0_plus+r1_plus+r2_plus)/(eps*(omega+S*k))

    #density/longitudinal velocity (r-)
    h0=hyp.Hypergeometric2F1(a=(-S*eps/(odd)-eps*kappa_minus)/2,b=(-S*eps/(odd)-eps*kappa_minus)/2+0.5,c=1-(eps*S)/(2*odd)-kappa_minus*eps,z=z,n=10)
    h1=hyp.Hypergeometric2F1(a=(-S*eps/(odd)-eps*kappa_minus)/2+1,b=(-S*eps/(odd)-eps*kappa_minus)/2+1.5,c=1-(eps*S)/(2*odd)-kappa_minus*eps+1,z=z,n=10)
    h2=hyp.Hypergeometric2F1(a=(-S*eps/(odd)-eps*kappa_minus)/2+2,b=(-S*eps/(odd)-eps*kappa_minus)/2+2.5,c=1-(eps*S)/(2*odd)-kappa_minus*eps+2,z=z,n=10)

    r0_minus=(eps*(2*S**2+odd**2*(kappa_minus**2-k**2)+omega_B+3*S*odd*kappa_minus)+z*(-S*eps**2+S*odd-2*S*eps*odd*kappa_minus+odd**2*kappa_minus*(1-kappa_minus*eps)))*h0
    r1_minus=-z*(S+odd*kappa_minus)*(S*eps+odd*(kappa_minus*eps-1))*(S*eps*(2*z-3)+odd*(2-3*z+3*kappa_minus*eps*(z-1)))/(S*eps+2*odd*(kappa_minus*eps-1))*h1
    r2_minus=((1-z)*z**2)*(S+odd*kappa_minus)*(S*eps+odd*(kappa_minus*eps-1))*(S*eps+odd*(kappa_minus*eps-2))*(S*eps+odd*(kappa_minus*eps-3))/((S*eps+2*odd*(kappa_minus*eps-1))*(S*eps+2*odd*(kappa_minus*eps-2)))*h2
    r_minus=(-1j*np.tanh(y/eps)*z**(-S*eps/(2*odd)-kappa_minus*eps/2))*(r0_minus+r1_minus+r2_minus)/(eps*odd*(omega+S*k))

    #Final fields
    r=(r_plus + r_minus)
    u=-r
    n=(n0/(2*S))*r

    n=n*np.exp(1j*k*x)
    u=u*np.exp(1j*k*x)
    v=v*np.exp(1j*k*x)

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]

    return sol
name="viscous_antiyanai_theo2"

datan=[[func(x=i,y=j)[0] for j in y] for i in x]
datau=[[func(x=i,y=j)[1] for j in y] for i in x]
datav=[[func(x=i,y=j)[2] for j in y] for i in x]

datan=transpose_matrix(datan)/np.max(datan)
datau=transpose_matrix(datau)/np.max(datau)
datav=transpose_matrix(datav)/np.max(datav)

fig,ax=plt.subplots(figsize=(9,9))
plt.imshow(datan, cmap="coolwarm",extent=[xmin,xmax,ymin,ymax],aspect=xmax/ymax)
plt.xlim(1.05*xmin,1.05*xmax)
plt.ylim(1.05*ymin,1.05*ymax)
plt.clim=(-1,1)
ax.set_xlabel("x/ϵ",size=30,fontproperties=prop)
ax.set_ylabel("y/ϵ",size=30,fontproperties=prop)
ax.set_xticks(labels=np.asarray(np.linspace(float(xmin), float(xmax),7)),ticks=np.asarray(np.linspace(float(xmin), float(xmax),7)),size=25,fontproperties=prop)
ax.set_xticks(labels=[" " for i in range(0,31)],ticks=np.asarray(np.linspace(float(xmin), float(xmax),31)),minor="True")
ax.set_yticks(labels=np.asarray(np.linspace(float(ymin), float(ymax),7)),ticks=np.asarray(np.linspace(float(ymin), float(ymax),7)),size=25,fontproperties=prop)
ax.set_yticks(labels=[" " for i in range(0,31)],ticks=np.asarray(np.linspace(float(ymin), float(ymax),31)),minor="True")
ax.set_xticklabels([f"{label:.2f}" for label in np.asarray(np.linspace(float(xmin), float(xmax),7))],fontproperties=prop)
ax.set_yticklabels([f"{label:.2f}" for label in np.asarray(np.linspace(float(ymin), float(ymax),7))],fontproperties=prop)
ax.tick_params(right=True, left=True, top=True, bottom=True, direction="in",width=3,length=6,pad=10,which="major")
ax.tick_params(right=True, left=True, top=True, bottom=True,direction="in",width=3,length=3,pad=10,which="minor")
for axis in ['top','bottom','left','right']:
    ax.spines[axis].set_linewidth(3)
U=[]
V=[]
X, Y = np.meshgrid(np.linspace(xmin, xmax, 20,endpoint=False), np.linspace(ymin, ymax, 20,endpoint=False))
for row in datau[::10]:
    U.append(row[::10])
for row in datav[::10]:
    V.append(row[::10])
U=np.array(U)
V=np.array(V)
plt.rcParams['contour.negative_linestyle'] = 'solid'
plt.contour(x,y,datan,levels=[-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75],colors="white",linewidths=2)
plt.quiver(X[1:,1:], Y[1:,1:], U[1:,1:], V[1:,1:], color='black',pivot="mid",scale=10*np.max(U))
width=np.arctanh(0.95)
plt.plot([xmin*0.99,xmax*0.99],[width,width],color="green",linestyle="dashed",linewidth=2)
plt.plot([xmin*0.99,xmax*0.99],[-width,-width],color="green",linestyle="dashed",linewidth=2)
#ax.text(0.67, 0.95, "  η$_o$="+str(round(odd,1))+"  ", transform=ax.transAxes, fontsize=40,fontproperties=prop, verticalalignment='top',bbox=boxprops)
#ax.text(0.62, 0.95, "k=k$_{lim}$-0.1", transform=ax.transAxes, fontsize=40,fontproperties=prop, verticalalignment='top',bbox=boxprops)
ax.text(0.67, 0.95, "  k=k$_{lim}$  ", transform=ax.transAxes, fontsize=40,fontproperties=prop, verticalalignment='top',bbox=boxprops)
#plt.title("η$_o$="+str(odd),fontproperties=prop,size=40)
plt.tight_layout()
plt.savefig("theo_modes/"+name+".png")
plt.close()