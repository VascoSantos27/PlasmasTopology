import numpy as np
import dedalus.public as d3
import logging
import matplotlib.pyplot as plt
import h5py

from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm, colors

logger = logging.getLogger(__name__)
plt.rcParams.update({
#    "text.usetex": True,
#    "font.family": "serif",
#    "font.serif": ["New Century Schoolbook"],
    "figure.figsize": (7,4),
#    "figure.constrained_layout.use": True
})

def simpleaxis(ax,xlabel,ylabel,rotation=90):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.get_xaxis().tick_bottom()
    ax.get_yaxis().tick_left()
    ax.set_xlabel(xlabel,size=18)
    ax.set_ylabel(ylabel,size=18,rotation=rotation)
    return ax

#Quantum number of the modified Pöschl-Teller problem
def PTmode(omega,k,a):
    l=np.emath.sqrt(0.25+a*(a-np.divide(k,omega,where=omega!=0) ))-.5
    mu=np.emath.sqrt(k**2+a**2-omega**2)
    mode = l - np.abs(mu)
    return mode.real


# Parameters
Nx = 500
#Nx = 61
dtype = np.complex128


# Bases
zcoord = d3.Coordinate('z')
dist = d3.Distributor(zcoord, dtype=dtype)
#basis = d3.Chebyshev(zcoord, size=Nx, bounds=(-1,1))
basis =d3.Legendre(zcoord, size=Nx, bounds=(-20,20),dealias=3/2)

# Fields
n = dist.Field(name='n', bases=basis)
u = dist.Field(name='u', bases=basis)
v = dist.Field(name='v', bases=basis)
dudz = dist.Field(name='dudz', bases=basis)
dvdz = dist.Field(name='dvdz', bases=basis)
ω = dist.Field(name='ω')
kx = dist.Field(name='kx')

tau_1 = dist.Field(name='tau_1')
tau_2 = dist.Field(name='tau_2')
tau_3 = dist.Field(name='tau_3')
tau_4 = dist.Field(name='tau_4')
#tau_5 = dist.Field(name='tau_5')
#tau_6 = dist.Field(name='tau_6')

# Substitutions
alpha=3.0
beta=0.2#0.5#1.0/6.0
dt = lambda A: -1j*ω*A
dx = lambda A: 1j*kx*A
dz = lambda A: d3.Differentiate(A, zcoord)
z = dist.local_grid(basis)
jacob = dist.Field(bases=basis)
jacob['g'] = 1
Omega = dist.Field(bases=basis)
Omega['g'] = alpha*z
NuHall = dist.Field(bases=basis)
NuHall['g'] = beta*z

localization = dist.Field(name='localization', bases=basis)

lift_basis = basis.derivative_basis(1)
lift = lambda A: d3.Lift(A, lift_basis, -1)

# Simulation param
tol = 10.0 #alpha+2.0 # truncation of eigenvalues
# omegaTarget = 1   #for eigenmode grabbing

ks = []
omegas = []
ks_gap = []
omegas_gap = []
ks_bulk = []
omegas_bulk = []

rangeMs = np.linspace(-10, 10, 50 + 1)  #  wavenumbers


# Problem
"""problem = d3.EVP([n,u, v,dudz,dvdz,tau_1,tau_2,tau_3,tau_4], eigenvalue=ω, namespace=locals())
problem.add_equation("dudz - jacob*dz(u) + lift(tau_3) = 0")
problem.add_equation("dvdz - jacob*dz(v) + lift(tau_4) = 0")
problem.add_equation("dt(n) + dx(u) + jacob*dz(v)   + lift(tau_1)   = 0")
problem.add_equation("dt(u) + dx(n) - Omega*v - NuHall*( dx(dx(v)) + jacob*dz( dvdz ) )   = 0")
problem.add_equation("dt(v) + jacob*dz(n) + Omega*u  + NuHall*( dx(dx(u)) + jacob*dz( dudz ) )  + lift(tau_2)  = 0")"""

problem = d3.EVP([n,u, v,tau_1,tau_2], eigenvalue=ω, namespace=locals())
problem.add_equation("dt(n) + dx(u) + dz(v)   + lift(tau_1)   = 0")
problem.add_equation("dt(u) + dx(n) - Omega*v - NuHall*( dx(dx(v)) + dz( dz(v) ) )   = 0")
problem.add_equation("dt(v) + dz(n) + Omega*u  + NuHall*( dx(dx(u)) + dz( dz(u) ) )  + lift(tau_2)  = 0")


#Boundary
problem.add_equation("n(z=-20) = 0")
problem.add_equation("n(z=20) = 0")
#problem.add_equation("dvdz(z=-1) = 0")
#problem.add_equation("dvdz(z=1) = 0")

#problem.add_equation("v(z=1) = 0")
#problem.add_equation("v(z=-1) = 0")
#problem.add_equation("u(z=1) = 0")
#problem.add_equation("u(z=-1) = 0")



#problem.add_equation("v(z=0) = 0")
#problem.add_equation("u(z=0) = 0")




# Solve
solver = problem.build_solver()
evals = []

evalsIdx = []
evalsIdx_bulk = []
evalsIdx_gap = []
energyInfinite =[]
energyInfinite_gap =[]
loc_gap =[]
loc_bulk =[]
loc_total =[]
dBipr_gap =[]
dBipr_bulk =[]
dBipr_total =[]

for m in rangeMs:
    kx['g'] = m
    solver.solve_dense(solver.subproblems[0], rebuild_matrices=True)
    evals = solver.eigenvalues[np.abs(solver.eigenvalues) < tol]



    for idx, omi in enumerate(solver.eigenvalues):
        if np.abs(omi)<tol:
            omegas += [omi]
            ks += [m]
            evalsIdx += [idx]
            omegaTarget = omi.real
            idxGrab = np.argmin(np.abs(omegaTarget - solver.eigenvalues.real))
            solver.set_state(idxGrab, solver.subsystems[0])
            energy = u['g'] * (u['g']).conjugate() + v['g'] * (v['g']).conjugate() + n['g'] * (n['g']).conjugate()
            energyInfinite += [ energy[0].real ]
            localization['g'] = 1.0 * energy
            loc_total += [sum(np.abs(localization['c']))]
            energy_field = dist.Field(name='energy_field', bases=basis)
            energy_square_field = dist.Field(name='energy_square_field', bases=basis)
            energy_field['g'] = energy #/ (1 - z ** 2)
            energy_square_field['g'] = (energy ** 2) #/ (1 - z ** 2)
            total_energy=d3.Integrate(energy_field).evaluate()['g']
            total_energy_square=d3.Integrate(energy_square_field).evaluate()['g']
            ipr = np.real_if_close(total_energy_square, tol=100) / np.real_if_close(total_energy, tol=100)

            dBipr_total += [np.log10(np.abs(ipr))]

            if (omi.real)**2 < m**2 + alpha**2*(1-(beta/alpha)*m**2)**2 :
                ks_gap += [m]
                omegas_gap += [omi.real]
                evalsIdx_gap += [idx]
                energyInfinite_gap += [energy[0].real]
                loc_gap += [ sum(np.abs(localization['c']))]
                dBipr_gap += [np.log10(np.abs(ipr))]
            else :
                ks_bulk += [m]
                omegas_bulk += [omi.real]
                evalsIdx_bulk += [idx]
                loc_bulk += [ sum(np.abs(localization['c']))]
                dBipr_bulk += [np.log10(np.abs(ipr))]





omegas, ks = np.array(omegas), np.array(ks)
omegas_gap, ks_gap = np.array(omegas_gap), np.array(ks_gap)
omegas_bulk, ks_bulk = np.array(omegas_bulk), np.array(ks_bulk)
energyInfinite = np.array(energyInfinite)
energyInfinite_gap = np.array(energyInfinite_gap)
loc_gap = np.array(loc_gap)
loc_bulk = np.array(loc_bulk)
loc_total = np.array(loc_total)

dBipr_gap = np.array(dBipr_gap)
dBipr_bulk = np.array(dBipr_bulk)

# print("tamanho dos arrays (tem de ser iguais):")
print(len(ks),len(omegas),len(evalsIdx),len(energyInfinite))
print(len(ks_gap),len(omegas_gap),len(evalsIdx_gap),len(energyInfinite_gap))


fig,ax = plt.subplots()
ax.grid()
ax=simpleaxis(ax,r"$k\epsilon$",r"$\omega\epsilon/S$")

# Compute the PTmode values for each (omega, k) pair
#pt_values = PTmode(omegas, ks, alpha)

conditionEnergy = energyInfinite_gap <= 0.005
#conditionPT = np.logical_and(np.real(pt_values)<=6 , np.real(pt_values)>=-2)
# Define your colormap min and max values
#colormap_min = np.min(energyInfinite_gap[conditionEnergy])  #0.0#2.0#np.min(pt_values)  #1#-3#  or set a specific minimum value
#colormap_max = np.max(energyInfinite_gap[conditionEnergy])  #1.0#14#6.0#np.max(pt_values)  #15#3# or set a specific maximum value

colormap_min = min(np.min(loc_gap[conditionEnergy]),np.min(loc_bulk))  #0.0#2.0#np.min(pt_values)  #1#-3#  or set a specific minimum value
colormap_max = max(np.max(loc_gap[conditionEnergy]),np.max(loc_bulk))  #1.0#14#6.0#np.max(pt_values)  #15#3# or set a specific maximum value

#colormap_min = min(np.min(dBipr_gap[conditionEnergy]),np.min(dBipr_bulk))  #0.0#2.0#np.min(pt_values)  #1#-3#  or set a specific minimum value
#colormap_max = max(np.max(dBipr_gap[conditionEnergy]),np.max(dBipr_bulk))  #1.0#14#6.0#np.max(pt_values)  #15#3# or set a specific maximum value


#scatter = ax.scatter(ks, omegas, s=10, c=pt_values, vmin=colormap_min, vmax=colormap_max, zorder=5, cmap='rainbow')
#scatter = ax.scatter(ks, omegas, s=10, c=localiz, vmin=colormap_min, vmax=colormap_max, zorder=5)
#scatter = ax.scatter(ks, omegas, s=10, c=-np.log10(energyInfinite), vmin=colormap_min, vmax=colormap_max, zorder=5)

scatter_bulk = ax.scatter(ks_bulk, omegas_bulk, s=2,  c=loc_bulk, vmin=colormap_min, vmax=colormap_max, zorder=2, cmap='rainbow')
scatter = ax.scatter(ks_gap[conditionEnergy], omegas_gap[conditionEnergy], s=10, c=loc_gap[conditionEnergy], vmin=colormap_min, vmax=colormap_max, zorder=5, cmap='rainbow')

#scatter_bulk = ax.scatter(ks_bulk, omegas_bulk, s=2,  c=dBipr_bulk, vmin=colormap_min, vmax=colormap_max, zorder=2, cmap='rainbow')
#scatter = ax.scatter(ks_gap[conditionEnergy], omegas_gap[conditionEnergy], s=10, c=dBipr_gap[conditionEnergy], vmin=colormap_min, vmax=colormap_max, zorder=5, cmap='rainbow')



ax.set_yscale("linear")
#ax.set_xlim((-6,6))
ax.set_ylim((-tol,tol))

# Add a colorbar with a label to explain the PTmode values
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label(r'$\sum\mathcal{E}(\kappa)$')

# Generate a range of x values
x_values = np.linspace(-10, 10, 200)
x_values_inside = np.linspace(-np.sqrt(alpha/beta), np.sqrt(alpha/beta), 200)
kcrt=np.sqrt(alpha/beta)

#Gap
ax.plot([kcrt,kcrt],[-np.sqrt(kcrt**2 + alpha**2*(1-(beta/alpha)*kcrt**2)**2),np.sqrt(kcrt**2 + alpha**2*(1-(beta/alpha)*kcrt**2)**2)],color="grey",linestyle="dashed",linewidth=2)
ax.plot([-kcrt,-kcrt],[-np.sqrt(kcrt**2 + alpha**2*(1-(beta/alpha)*kcrt**2)**2),np.sqrt(kcrt**2 + alpha**2*(1-(beta/alpha)*kcrt**2)**2)],color="grey",linestyle="dashed",linewidth=2)

# Plot the functions

ax.plot(x_values_inside,x_values_inside, color='red',linewidth=2)

ax.plot(x_values_inside,0.5*x_values_inside+0.5*np.sqrt((1-4.*beta)*x_values_inside**2+4*alpha), color='green',linewidth=2)
ax.plot(x_values_inside,0.5*x_values_inside-0.5*np.sqrt((1-4.*beta)*x_values_inside**2+4*alpha), color='green',linewidth=2)

ax.plot(x_values[x_values> kcrt],-0.5*x_values[x_values> kcrt]-0.5*np.sqrt((1+4.*beta)*x_values[x_values> kcrt]**2-4*alpha), color='green',linewidth=2)
ax.plot(x_values[x_values< -kcrt],-0.5*x_values[x_values<-kcrt]+0.5*np.sqrt((1+4.*beta)*x_values[x_values<-kcrt]**2-4*alpha), color='green',linewidth=2)


ax.plot(x_values[x_values> np.sqrt(alpha/beta)],-x_values[x_values> np.sqrt(alpha/beta)], color='red',linewidth=2)
ax.plot(x_values[x_values<-np.sqrt(alpha/beta)],-x_values[x_values< -np.sqrt(alpha/beta)], color='red',linewidth=2)

ax.plot(x_values, np.sqrt(x_values**2 + alpha**2*(1-(beta/alpha)*x_values**2)**2), color='black',linestyle="dashed",linewidth=5)
ax.plot(x_values, -np.sqrt(x_values**2 + alpha**2*(1-(beta/alpha)*x_values**2)**2), color='black',linestyle="dashed",linewidth=5)


ax.fill_between(x_values, np.sqrt(x_values**2 + alpha**2*(1-(beta/alpha)*x_values**2)**2), tol, color='lightgrey', alpha=0.5)  # alpha controls the transparency
ax.fill_between(x_values, -np.sqrt(x_values**2 + alpha**2*(1-(beta/alpha)*x_values**2)**2), -tol, color='lightgrey', alpha=0.5)  # alpha controls the transparency
plt.tight_layout()
plt.savefig(f"./beta_with_odd_{beta}.png")
plt.show()





##############################################################
#
# RECONSTRUÇAO DOS MODOS
#
#############################################################
#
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
    if (omi.real)**2 < m**2 + alpha**2*(1-(beta/alpha)*m**2)**2:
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

#pt_values_gap = PTmode(omegas_gap,ks_gap,alpha)
#conditionPT = np.abs(pt_values_gap)<=alpha-.9
#omegaClear = omegas_gap[conditionPT] #retiramos os modos que sabemos que têm numeros quanticos estapafurdios

omegaClear = omegas_gap #NAO retiramos os modos que sabemos que têm numeros quanticos estapafurdios
kClear = ks_gap

z = dist.local_grid(basis)
for tar in omegaClear:
    omegaTarget = tar
    indice=omegaClear.tolist().index(tar)
    idxGrab = np.argmin(np.abs(omegaTarget-solver.eigenvalues.real))
    ktar=kClear[indice]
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
    print('ENERGIA z=1',energy[0],'ENERGIA z=-1',energy[-1])


    figZ, (axZ1,axZ2) = plt.subplots(2)

    if energy[0].real<0.005 :

        axZ1.plot(z,ng, label=r"$n(z)$")
        axZ1.plot(z,ug, label=r"$u(z)$")
        axZ1.plot(z,vg, label=r"$v(z)$")
        axZ1.legend(loc="lower right")
        axZ1.set_ylabel(r"mode structure")
        axZ1.set_xlabel(r"z")
        axZ1.text(0.1, 0.35, f"IPR:{IPR[0]}", transform=axZ1.transAxes, ha='left', va='center', fontsize=12, color='red')
        axZ1.text(0.1, 0.25, f"loc:{loc_normalized[0]}", transform=axZ1.transAxes, ha='left', va='center', fontsize=12, color='red')

        #axZ2.plot(range(len(n['c'])), np.abs(n['c']))
        #axZ2.plot(range(len(u['c'])), np.abs(u['c']))
        #axZ2.plot(range(len(v['c'])), np.abs(v['c']))
        axZ2.plot(range(len(localization['c'])), np.abs(localization['c'])/np.max(np.abs(localization['c'])))
        Sum=sum(np.abs(localization['c']))
        axZ2.text(0.85, 0.35, f"sum:{Sum}", transform=axZ2.transAxes, ha='right', va='center', fontsize=12, color='red')


        plt.savefig(f"./modeprofiles_beta_vis/beta_with_odd_eigenvector_z_{omegaTarget}.png")
        #plt.show()



"""        #figY, axY1 = plt.subplots()

        figY, (axY1, axY2) = plt.subplots(2)
        ng = (n['g']).real
        ug = (u['g']).real
        vg = (v['g']).real
        nsave=n['g']
        usave=u['g']
        vsave=v['g']

        #Store mode profiles
        with h5py.File(f'modeprofiles_beta_vis/modedata_ω_{omegaTarget}_k_{ktar}_μ^2_{omegaTarget ** 2 - 1.0 - alpha ** 2}.h5', 'w') as f:
            f.create_dataset('density', data=nsave)
            f.create_dataset('velocity in x', data=usave)
            f.create_dataset('velocity in y', data=vsave)

        axY1.set_ylim(-1, 1)
        axY1.plot(np.arctanh(z),ng, label=r"$n(y)$")
        axY1.plot(np.arctanh(z),ug, label=r"$u(y)$")
        axY1.plot(np.arctanh(z),vg, label=r"$v(y)$")
        axY1.legend(loc="lower right")
        color = 'tab:red'
        axY1.set_ylabel(r"mode structure", color=color)
        axY1.tick_params(axis='y', labelcolor=color)
        axY1.set_xlabel(r"$y/\epsilon$")

        axY1.text(0.1, 0.35, f"ω:{omegaTarget}", transform=axY1.transAxes, ha='left', va='center', fontsize=12, color='red')
        axY1.text(0.1, 0.25, f"μ^2:{omegaTarget ** 2 - 1.0 - alpha ** 2}", transform=axY1.transAxes, ha='left', va='center', fontsize=12, color='red')



        axY3 = axY2.twinx()  # instantiate a second axes that shares the same x-axis
        color = 'tab:blue'
        axY2.set_ylabel(r"$V(y/\epsilon)$", color=color)  # we already handled the x-label with ax1
        axY2.set_ylim(-max(np.abs(mu_square),np.abs(Vamp))*1.1,0)
        axY3.set_ylim(0,max(energy)*1.1 )
        axY2.plot(np.arctanh(z), -np.abs(Vamp) * (1 - z ** 2), 'k--', color=color)
        axY2.axhline(y=-np.abs(mu_square), color='r', linestyle='-.')

        axY3.plot(np.arctanh(z),energy,'k')

        axY2.text(0.1, 0.35, f"E(-1):{energy[0].real}", transform=axY2.transAxes, ha='left', va='center', fontsize=12, color='red')
        axY2.text(0.1, 0.25, f"E(1):{energy[-1].real}", transform=axY2.transAxes, ha='left', va='center',
                  fontsize=12, color='red')

        axY2.tick_params(axis='y', labelcolor=color)

        plt.savefig(f"./modeprofiles_beta_vis/beta_with_odd_eigenvector_y_{omegaTarget}.png")"""
        #plt.show()

