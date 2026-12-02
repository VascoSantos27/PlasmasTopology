import numpy as np
import dedalus.public as d3
import logging
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm, colors
import h5py

logger = logging.getLogger(__name__)
plt.rcParams.update({
#    "text.usetex": True,
    "font.family": "fira",
#    "font.serif": ["New Century Schoolbook"],
    "figure.figsize": (7,4),
#    "figure.constrained_layout.use": True
})

def simpleaxis(ax,xlabel,ylabel,rotation=90):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.get_xaxis().tick_bottom()
    ax.get_yaxis().tick_left()
    ax.set_xlabel(xlabel,size=20)
    ax.set_ylabel(ylabel,size=20,rotation=rotation)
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

ax=simpleaxis(ax,r"$k\epsilon$",r"$\omega\epsilon/S$")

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

scatter_cross = ax.scatter(ks_cross, omegas_cross, s=12, c=pt_values_cross, vmin=colormap_min, vmax=colormap_max, cmap='rainbow', marker='x', zorder=5)
scatter_dot = ax.scatter(ks_dot[conditionPT ], omegas_dot[conditionPT ], s=12, c=pt_values_dot[conditionPT ], vmin=colormap_min, vmax=colormap_max, cmap='rainbow', marker='.', zorder=5)

ax.set_yscale("linear")
ax.set_xlim((-kmax,kmax))
ax.set_ylim((-tol,tol))

# Add a colorbar with a label to explain the PTmode values
cbar = plt.colorbar(scatter_dot, ax=ax)
cbar.set_label(r'$\sum\mathcal{E}(\kappa)$',fontsize=20)
cbar.ax.tick_params(labelsize=20)

#analytical results as guide for the eyes


# Generate a range of x values
x_values = np.linspace(-(kmax), kmax, 1000)

# Plot the functions
ax.plot(x_values,x_values, color='red',linewidth=2)
ax.plot(x_values,-x_values, color='red',linewidth=2)
ax.plot(x_values, np.sqrt(x_values**2 + alpha**2), color='black',linewidth=5,linestyle='dashed')
#ax.plot(x_values,0.5*x_values + 0.5*np.sqrt(x_values**2 + 4*alpha), color='green',linewidth=2)
ax.plot(x_values, -np.sqrt(x_values**2 + alpha**2), color='black',linewidth=5,linestyle='dashed')
#ax.plot(x_values,0.5*x_values - 0.5*np.sqrt(x_values**2 + 4*alpha), color='green',linewidth=2)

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
    plt.contour(X,Y,Z,levels=[1.0],colors="blue")

plt.text(3,0.5,"$\mathcal{C}_0=0$",fontsize=30,color="black",weight="bold",zorder=6)
plt.text(-1.2,-4.5,"$\mathcal{C}_-=-2$",fontsize=30,color="black",weight="bold",zorder=6)
plt.text(-1,3.8,"$\mathcal{C}_+=2$",fontsize=30,color="black",weight="bold",zorder=6)
plt.tight_layout()
plt.savefig(f"./edge_no_odd_alpha_{alpha}.png")
plt.show()




print("Modos do Hiato para K=1")




ks = []
omegas = []
ks_gap = []
omegas_gap = []
ks_bulk = []
omegas_bulk = []

m=1.0
kx['g'] = m
solver.solve_dense(solver.subproblems[0], rebuild_matrices=True)
evals = solver.eigenvalues[np.abs(solver.eigenvalues) < tol]
sorted_evals = np.sort(solver.eigenvalues.real)
for omi in sorted_evals :
    omegas += [omi.real]
    ks += [m]
    if (omi.real)**2 < m**2+alpha**2 :
        ks_gap += [m]
        omegas_gap += [omi.real]
    else :
        ks_bulk += [m]
        omegas_bulk += [omi.real]

#print(omegas_gap)
#print(ks_gap)

omegas, ks = np.array(omegas), np.array(ks)
omegas_gap, ks_gap = np.array(omegas_gap), np.array(ks_gap)
omegas_bulk, ks_bulk = np.array(omegas_bulk), np.array(ks_bulk)

pt_values_gap = PTmode(omegas_gap,ks_gap,alpha)
conditionPT = np.abs(pt_values_gap)<=alpha-.9
omegaClear = omegas_gap[conditionPT] #retiramos os modos que sabemos que têm numeros quanticos estapafurdios
kClear = ks_gap[conditionPT]

z = dist.local_grid(basis)
for tar in omegaClear:
    #omegaTarget=omegas_gap[-3]
    omegaTarget = tar
    indice=omegaClear.tolist().index(tar)
    ktar=kClear[indice]
    idxGrab = np.argmin(np.abs(omegaTarget-solver.eigenvalues.real))
    subsys  = solver.subsystems[0]
    solver.set_state(idxGrab,subsys)
    ng = (n['g']).real
    ug = (u['g']).real
    vg = (v['g']).real

    Vamp=-alpha * (m /np.abs(omegaTarget) + alpha)
    mu_square=omegaTarget ** 2 - 1.0 - alpha ** 2

    energy = u['g']*(u['g']).conjugate() + v['g']*(v['g']).conjugate() + n['g']*(n['g']).conjugate()
    energy_field=dist.Field(name='energy_field', bases=basis)
    localization = dist.Field(name='localization', bases=basis)
    energy_square_field = dist.Field(name='energy_square_field', bases=basis)
    energy_field['g'] = energy/(1-z**2)
    #localization['g'] = np.abs(Vamp)*energy
    localization['g'] = 1.0 * energy
    energy_square_field['g'] = (energy**2)/(1-z**2)
    total_energy=d3.Integrate(energy_field).evaluate()['g']
    total_energy_square=d3.Integrate(energy_square_field).evaluate()['g']
    total_loc=d3.Integrate(localization).evaluate()['g']

    IPR=np.real_if_close(total_energy_square, tol=100)/np.real_if_close(total_energy, tol=100)
    loc_normalized = np.real_if_close(total_loc, tol=100)/np.real_if_close(total_energy, tol=100)

    print("Integral da energia",total_energy,"Quadrado",total_energy_square)
    print("Inverse Participation rate",IPR)



    figZ, (axZ1,axZ2) = plt.subplots(2)

    axZ1.plot(z,ng, label=r"$n(z)$")
    axZ1.plot(z,ug, label=r"$u(z)$")
    axZ1.plot(z,vg, label=r"$v(z)$")
    axZ1.legend(loc="lower right")
    axZ1.set_ylabel(r"mode structure")
    axZ1.set_xlabel(r"z")
    axZ1.axvline(x=0.95, color='green', linestyle='--')
    #axZ1.axvline(x=-0.95, color='green', linestyle='--')
    axZ1.text(0.1, 0.35, f"IPR:{IPR[0]}", transform=axZ1.transAxes, ha='left', va='center', fontsize=12, color='red')
    axZ1.text(0.1, 0.25, f"loc:{loc_normalized[0]}", transform=axZ1.transAxes, ha='left', va='center', fontsize=12, color='red')

    #axZ2.plot(range(len(n['c'])), np.abs(n['c']))
    #axZ2.plot(range(len(u['c'])), np.abs(u['c']))
    #axZ2.plot(range(len(v['c'])), np.abs(v['c']))
    axZ2.plot(range(len(localization['c'])), np.abs(localization['c']))
    Sum=sum(np.abs(localization['c']))
    axZ2.text(0.85, 0.35, f"sum:{Sum}", transform=axZ2.transAxes, ha='right', va='center', fontsize=12, color='red')


    plt.savefig(f"./modeprofiles_edge/tanh_no_odd_eigenvector_z_{omegaTarget}.png")
    #plt.show()



    #figY, axY1 = plt.subplots()

    figY, (axY1, axY2) = plt.subplots(2)
    ng = (n['g']).real
    ug = (u['g']).real
    vg = (v['g']).real
    
    #Store mode profiles
    with h5py.File(f'modeprofiles_edge/modedata_ω_{omegaTarget}_k_{ktar}_μ^2_{omegaTarget ** 2 - 1.0 - alpha ** 2}.h5', 'w') as f:
        f.create_dataset('density', data=ng)
        f.create_dataset('velocity in x', data=ug)
        f.create_dataset('velocity in y', data=vg)

    axY1.set_ylim(-1, 1)
    axY1.plot(np.log(z/(1-z)),ng, label=r"$n(y)$")
    axY1.plot(np.log(z/(1-z)),ug, label=r"$u(y)$")
    axY1.plot(np.log(z/(1-z)),vg, label=r"$v(y)$")
    axY1.legend(loc="lower right")
    color = 'tab:red'
    axY1.set_ylabel(r"mode structure", color=color)
    axY1.tick_params(axis='y', labelcolor=color)
    axY1.set_xlabel(r"$y/\epsilon$")
    axY1.axvline(x=np.log(19), color='green', linestyle='--')
    axY1.axvline(x=-np.log(19), color='green', linestyle='--')
    axY1.text(0.1, 0.35, f"ω:{omegaTarget}", transform=axY1.transAxes, ha='left', va='center', fontsize=12, color='red')
    axY1.text(0.1, 0.25, f"μ^2:{omegaTarget ** 2 - 1.0 - alpha ** 2}", transform=axY1.transAxes, ha='left', va='center', fontsize=12, color='red')



    axY3 = axY2.twinx()  # instantiate a second axes that shares the same x-axis
    color = 'tab:blue'
    axY2.set_ylabel(r"$V(y/\epsilon)$", color=color)  # we already handled the x-label with ax1
    axY2.set_ylim(-max(np.abs(mu_square),np.abs(Vamp))*1.1,0)
    axY3.set_ylim(0,max(energy)*1.1 )
    axY2.plot(np.log(z/(1-z)), -np.abs(Vamp) * (1 - z ** 2), 'k--')
    axY2.axhline(y=-np.abs(mu_square), color='r', linestyle='-.')

    axY3.plot(np.arctanh(z),energy)


    axY2.tick_params(axis='y', labelcolor=color)

    plt.savefig(f"./modeprofiles_edge/tanh_no_odd_eigenvector_y_{omegaTarget}.png")
    #plt.show()



