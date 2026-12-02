import numpy as np
import dedalus.public as d3
import logging
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm, colors
import h5py
from matplotlib import rcParams
from matplotlib import font_manager as fm

logger = logging.getLogger(__name__)
plt.rcParams.update({
#    "text.usetex": True,
    "font.family": "fira",
#    "font.serif": ["New Century Schoolbook"],
    "figure.figsize": (7,4),
#    "figure.constrained_layout.use": True
})

#Font settings
font_path= "HELIOS/cambria-italic.ttf"
prop = fm.FontProperties(fname=font_path,style='italic',weight="bold",size=30)
plt.rcParams["font.style"]="italic"

def simpleaxis(ax,xlabel,ylabel,rotation=90):
    #ax.spines['top'].set_visible(False)
    #ax.spines['right'].set_visible(False)
    ax.set_xticks(labels=np.asarray(np.linspace(float(-kmax), float(kmax),7)),ticks=np.asarray(np.linspace(float(-kmax), float(kmax),7)),size=25,fontproperties=prop)
    ax.set_xticks(labels=[" " for i in range(0,31)],ticks=np.asarray(np.linspace(float(-kmax), float(kmax),31)),minor="True")
    ax.set_yticks(labels=np.asarray(np.linspace(float(-kmax), float(kmax),7)),ticks=np.asarray(np.linspace(float(-kmax), float(kmax),7)),size=25,fontproperties=prop)
    ax.set_yticks(labels=[" " for i in range(0,31)],ticks=np.asarray(np.linspace(float(-kmax), float(kmax),31)),minor="True")
    ax.set_xticklabels([f"{label:.2f}" for label in np.asarray(np.linspace(float(-kmax), float(kmax),7))],fontproperties=prop)
    ax.set_yticklabels([f"{label:.2f}" for label in np.asarray(np.linspace(float(-kmax), float(kmax),7))],fontproperties=prop)
    ax.tick_params(right=True, left=True, top=True, bottom=True, direction="in",width=3,length=6,pad=10,which="major")
    ax.tick_params(right=True, left=True, top=True, bottom=True,direction="in",width=3,length=3,pad=10,which="minor")
    ax.set_xlabel(xlabel,size=25,fontproperties=prop)
    ax.set_ylabel(ylabel,size=25,rotation=rotation,fontproperties=prop)
    for axis in ['top','bottom','left','right']:
        ax.spines[axis].set_linewidth(3)
    return ax

#Quantum number of the modified Pöschl-Teller problem
def PTmode(omega,k,a):
    l=np.emath.sqrt(0.25+a*(a-np.divide(k,omega,where=omega!=0) ))-.5
    mu=np.emath.sqrt(k**2+a**2-omega**2)
    mode = l - np.abs(mu)
    return mode.real


# Parameters
#Nx = 127*1
Nx=201
dtype = np.complex128


# Bases
zcoord = d3.Coordinate('z')
dist = d3.Distributor(zcoord, dtype=dtype)
#basis = d3.Chebyshev(zcoord, size=Nx, bounds=(-1,1))
basis = d3.Legendre(zcoord, size=Nx, bounds=(0,1),dealias=3/2)

# Fields
n = dist.Field(name='n', bases=basis)
u = dist.Field(name='u', bases=basis)
v = dist.Field(name='v', bases=basis)
ω = dist.Field(name='ω')
kx = dist.Field(name='kx')

tau_1 = dist.Field(name='tau_1')
tau_2 = dist.Field(name='tau_2')
"""tau_3 = dist.Field(name='tau_3')
tau_4 = dist.Field(name='tau_4')
tau_5 = dist.Field(name='tau_5')
tau_6 = dist.Field(name='tau_6')
"""

# Substitutions
alpha=3.
kmax=6.0
dt = lambda A: -1j*ω*A
dx = lambda A: 1j*kx*A
dz = lambda A: d3.Differentiate(A, zcoord)
z = dist.local_grid(basis)
jacob = dist.Field(bases=basis)
jacob['g'] = z*(1-z)
Omega = dist.Field(bases=basis)
Omega['g'] = alpha*z

lift_basis = basis.derivative_basis(1)
lift = lambda A: d3.Lift(A, lift_basis, -1)


# Simulation param
tol=alpha+2.0  # truncation of eigenvalues

ks = []
omegas = []
ks_gap = []
omegas_gap = []
ks_bulk = []
omegas_bulk = []
rangeMs = np.linspace(-kmax, kmax, 100 + 1)  #  wavenumbers


# Problem
#problem = d3.EVP([n,u, v,tau_n1,tau_n2,tau_u1,tau_u2,tau_v1,tau_v2], eigenvalue=ω, namespace=locals())
problem = d3.EVP([n,u, v,tau_1,tau_2], eigenvalue=ω, namespace=locals())
problem.add_equation("dt(n) + dx(u) + jacob*dz(v) + lift(tau_1)  = 0")
problem.add_equation("dt(u) + dx(n) - Omega*v= 0")
problem.add_equation("dt(v) + jacob*dz(n) + Omega*u  + lift(tau_2) = 0")

#problem.add_equation("n(z=0) = 0")
#problem.add_equation("n(z=1) = 0")
#problem.add_equation("u(z=0) = 0")
#problem.add_equation("u(z=1) = 0")
problem.add_equation("v(z=0) = 0")
problem.add_equation("v(z=1) = 0")

#problem.add_equation("dz(n)(z=0)=0")
#problem.add_equation("dz(n)(z=1)=0")
#problem.add_equation("dz(v)(z=0)=0")
#problem.add_equation("dz(n)(z=1)=0")
#problem.add_equation("dz(u)(z=1)=0")
#problem.add_equation("dz(v)(z=1)=0")



# Solve
solver = problem.build_solver(max_ncc_terms=2,ncc_cutoff=1e-9)
evals = []
tol=alpha+2.0
cutoff=0
for m in rangeMs:
    kx['g'] = m
    solver.solve_dense(solver.subproblems[0], rebuild_matrices=True)
    evals = solver.eigenvalues[np.abs(solver.eigenvalues) < tol]
    #lets use only the fisrt half of the eigenvalues and modes, i.e. the most significant
   # evals = evals[:len(evals) // 2]
#    omegas += [omi.real for omi in evals]
#    ks += [m] * len(evals)
    for omi in evals :
        omegas += [omi.real]
        ks += [m]
        if (omi.real)**2 < m**2+alpha**2 :
            ks_gap += [m]
            omegas_gap += [omi.real]
        else :
            ks_bulk += [m]
            omegas_bulk += [omi.real]

omegas, ks = np.array(omegas), np.array(ks)
omegas_gap, ks_gap = np.array(omegas_gap), np.array(ks_gap)
omegas_bulk, ks_bulk = np.array(omegas_bulk), np.array(ks_bulk)

#plt.scatter(ks_gap,omegas_gap)
#plt.show()
#plt.scatter(ks_bulk,omegas_bulk)
#plt.show()

fig,ax = plt.subplots(figsize=(10,6))
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
ax.grid()

#ax=simpleaxis(ax,r"$k\epsilon$",r"$\omega\epsilon/S$")
ax=simpleaxis(ax,r"kϵ",r"ωϵ/S")

# Compute the PTmode values for each (omega, k) pair
pt_values = PTmode(omegas, ks, alpha)
# Define your colormap min and max values
colormap_min = -alpha# np.min(pt_values)  # or set a specific minimum value
colormap_max = alpha#np.max(pt_values)  # or set a specific maximum value

condition = omegas**2>ks**2+alpha**2
ks_cross, omegas_cross = ks[condition], omegas[condition]
ks_dot, omegas_dot = ks[~condition], omegas[~condition]

pt_values_cross  = PTmode(omegas_cross, ks_cross, alpha)
pt_values_dot  = PTmode(omegas_dot, ks_dot, alpha)

#sabemos que os estamos ligados tem de ter m<=l=alpha-a
conditionPT = np.abs(pt_values_dot)<=alpha-.9


#scatter = ax.scatter(ks, omegas, s=10, c=pt_values, vmin=colormap_min, vmax=colormap_max, cmap='rainbow', zorder=5)

scatter_cross = ax.scatter(ks_cross, omegas_cross, s=12, c="darkorange", vmin=colormap_min, vmax=colormap_max, cmap='rainbow', marker='x', zorder=5)
scatter_dot = ax.scatter(ks_dot[conditionPT ], omegas_dot[conditionPT ], s=12, c="darkorange", vmin=colormap_min, vmax=colormap_max, cmap='rainbow', marker='.', zorder=5)

ax.set_yscale("linear")
ax.set_xlim((-kmax,kmax))
ax.set_ylim((-tol,tol))

# Add a colorbar with a label to explain the PTmode values
#cbar = plt.colorbar(scatter_dot, ax=ax)
#cbar.set_label(r'$\sum\mathcal{E}(\kappa)$',fontsize=20)
#cbar.ax.tick_params(labelsize=20)

#analytical results as guide for the eyes


# Generate a range of x values
x_values = np.linspace(-(kmax), kmax, 1000)

# Plot the functions
ax.plot(x_values,x_values, color='red',linewidth=4)
ax.plot(x_values,-x_values, color='red',linewidth=4)
ax.plot(x_values, np.sqrt(x_values**2 + alpha**2), color='black',linewidth=5,linestyle='dashed')
#ax.plot(x_values,0.5*x_values + 0.5*np.sqrt(x_values**2 + 4*alpha), color='green',linewidth=2)
ax.plot(x_values, -np.sqrt(x_values**2 + alpha**2), color='black',linewidth=5,linestyle='dashed')
#ax.plot(x_values,0.5*x_values - 0.5*np.sqrt(x_values**2 + 4*alpha), color='green',linewidth=2)
ax.plot(x_values, 0*x_values, color='black',linewidth=5,linestyle='dashed')

ax.fill_between(x_values, np.sqrt(x_values**2 + alpha**2), tol, color='lightgrey', alpha=0.5)  # alpha controls the transparency
ax.fill_between(x_values, -np.sqrt(x_values**2 + alpha**2), -tol, color='lightgrey', alpha=0.5)  # alpha controls the transparency

if alpha==3 :
    import pandas as pd
    # Load the data
    """data1 = pd.read_csv("./analiticoMathematica/RossbyM1A3_raiz1_data.csv")
    data2 = pd.read_csv("./analiticoMathematica/RossbyM1A3_raiz2_data.csv")
    data3 = pd.read_csv("./analiticoMathematica/RossbyM1A3_raiz3_data.csv")
    data4 = pd.read_csv("./analiticoMathematica/RossbyM1A3_raiz4_data.csv")
    # Assuming the first column is 'x' and the second column is 'y', replace these with the actual column names if they are different
    x1 = data1.iloc[:, 0]  # First column
    y1 = data1.iloc[:, 1]  # Second column
    x2 = data2.iloc[:, 0]  # First column
    y2 = data2.iloc[:, 1]  # Second column
    x3 = data3.iloc[:, 0]  # First column
    y3 = data3.iloc[:, 1]  # Second column
    x4 = data4.iloc[:, 0]  # First column
    y4 = data4.iloc[:, 1]  # Second column

    ax.plot(x1, y1,  color='blue')
    ax.plot(x2, y2,  color='blue')
    ax.plot(x3, y3,  color='blue')
    ax.plot(x4, y4,  color='blue')"""

    c0=lambda k,w:k**2-w**2+alpha/4*(alpha+k/w)
    c1=(alpha**2)/4
    c2=lambda k,w:(alpha/16)*(alpha-k/w)
    lamb=lambda k,w:np.sqrt(c2(k,w))

    X,Y=np.meshgrid(x_values,x_values)
    Z=(c1**2-4*c0(X,Y)*c2(X,Y))/(8*c2(X,Y)*lamb(X,Y))-0.5
    plt.contour(X,Y,Z,levels=[1.0],colors="blue",linewidths=4)

plt.text(3,0.5,"$\mathcal{C}_0$=0",fontsize=30,color="black",weight="bold",zorder=6,fontproperties=prop)
plt.text(-1.2,-4.5,"$\mathcal{C}_-$=-2",fontsize=30,color="black",weight="bold",zorder=6,fontproperties=prop)
plt.text(-1,3.8,"$\mathcal{C}_+$=2",fontsize=30,color="black",weight="bold",zorder=6,fontproperties=prop)
plt.tight_layout()
plt.savefig(f"./edge_no_odd_alpha_{alpha}_reldisp.png")
plt.show()