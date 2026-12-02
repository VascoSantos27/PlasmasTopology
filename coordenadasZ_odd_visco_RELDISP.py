import numpy as np
import dedalus.public as d3
import logging
import matplotlib.pyplot as plt
import HELIOS.hypergeom_series as hyp
from matplotlib import rcParams
from matplotlib import font_manager as fm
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
Nx = 119
#Nx = 61
dtype = np.complex128


# Bases
zcoord = d3.Coordinate('z')
dist = d3.Distributor(zcoord, dtype=dtype)
#basis = d3.Chebyshev(zcoord, size=Nx, bounds=(-1,1))
basis =d3.Legendre(zcoord, size=Nx, bounds=(-1,1),dealias=3/2)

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
beta=0.2#0.5#1.0/6.0#0.15

kcrt=np.sqrt(alpha/beta)

dt = lambda A: -1j*ω*A
dx = lambda A: 1j*kx*A
dz = lambda A: d3.Differentiate(A, zcoord)
z = dist.local_grid(basis)
jacob = dist.Field(bases=basis)
jacob['g'] = 1-z**2
Omega = dist.Field(bases=basis)
Omega['g'] = alpha*z
NuHall = dist.Field(bases=basis)
NuHall['g'] = beta*z

localization = dist.Field(name='localization', bases=basis)

lift_basis = basis.derivative_basis(1)
lift = lambda A: d3.Lift(A, lift_basis, -1)

# Simulation param
tol = 25#alpha+7.0 # truncation of eigenvalues
# omegaTarget = 1   #for eigenmode grabbing

ks = []
omegas = []
ks_gap = []
omegas_gap = []
ks_bulk = []
omegas_bulk = []

rangeMs = np.linspace(-2.5*kcrt, 2.5*kcrt, 50 + 1)  #  wavenumbers
kmax=rangeMs[-1]
kmin=rangeMs[0]

# Problem
problem = d3.EVP([n,u, v,dudz,dvdz,tau_1,tau_2,tau_3,tau_4], eigenvalue=ω, namespace=locals())
problem.add_equation("dudz - jacob*dz(u) + lift(tau_3) = 0")
problem.add_equation("dvdz - jacob*dz(v) + lift(tau_4) = 0")
problem.add_equation("dt(n) + dx(u) + jacob*dz(v)   + lift(tau_1)   = 0")
problem.add_equation("dt(u) + dx(n) - Omega*v - NuHall*( dx(dx(v)) + jacob*dz( dvdz ) )   = 0")
problem.add_equation("dt(v) + jacob*dz(n) + Omega*u  + NuHall*( dx(dx(u)) + jacob*dz( dudz ) )  + lift(tau_2)  = 0")


#Boundary
problem.add_equation("n(z=-1) = 0")
problem.add_equation("n(z=1) = 0")
problem.add_equation("dudz(z=-1) = 0")
problem.add_equation("dudz(z=1) = 0")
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


fig,ax = plt.subplots(figsize=(10,6))
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
#ax.grid()
ax=simpleaxis(ax,r"kϵ",r"ωϵ/S")

# Compute the PTmode values for each (omega, k) pair,linewidth=2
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

#scatter_bulk = ax.scatter(ks_bulk, omegas_bulk, s=2,  c=loc_bulk, vmin=colormap_min, vmax=colormap_max, zorder=2, cmap='rainbow')
#scatter = ax.scatter(ks_gap[conditionEnergy], omegas_gap[conditionEnergy], s=10, c=loc_gap[conditionEnergy], vmin=colormap_min, vmax=colormap_max, zorder=5, cmap='rainbow')
scatter = ax.scatter(ks_gap[conditionEnergy], omegas_gap[conditionEnergy], s=15, c="darkorange", vmin=colormap_min, vmax=colormap_max, zorder=5, cmap='rainbow')

#scatter_bulk = ax.scatter(ks_bulk, omegas_bulk, s=2,  c=dBipr_bulk, vmin=colormap_min, vmax=colormap_max, zorder=2, cmap='rainbow')
#scatter = ax.scatter(ks_gap[conditionEnergy], omegas_gap[conditionEnergy], s=10, c=dBipr_gap[conditionEnergy], vmin=colormap_min, vmax=colormap_max, zorder=5, cmap='rainbow')



ax.set_yscale("linear")
ax.set_xlim((-2.5*kcrt,2.5*kcrt))
ax.set_ylim((-2.5*kcrt,2.5*kcrt))

# Add a colorbar with a label to explain the PTmode values
#cbar = plt.colorbar(scatter, ax=ax)
#cbar.set_label(r'$\sum\mathcal{E}(\kappa)$',fontsize=20)
#cbar.ax.tick_params(labelsize=20)

# Generate a range of x values
x_values = np.linspace(-15, 15, 400)
x_values_inside = np.linspace(-np.sqrt(alpha/beta), np.sqrt(alpha/beta), 400)

#Gap
ax.plot([kcrt,kcrt],[-np.sqrt(kcrt**2 + alpha**2*(1-(beta/alpha)*kcrt**2)**2),np.sqrt(kcrt**2 + alpha**2*(1-(beta/alpha)*kcrt**2)**2)],color="grey",linestyle="dashed",linewidth=2)
ax.plot([-kcrt,-kcrt],[-np.sqrt(kcrt**2 + alpha**2*(1-(beta/alpha)*kcrt**2)**2),np.sqrt(kcrt**2 + alpha**2*(1-(beta/alpha)*kcrt**2)**2)],color="grey",linestyle="dashed",linewidth=2)

# Plot the functions

ax.plot(x_values_inside,x_values_inside, color='red',linewidth=4)

#ax.plot(x_values_inside,0.5*x_values_inside+0.5*np.sqrt((1-4.*beta)*x_values_inside**2+4*alpha), color='green',linewidth=2)
#ax.plot(x_values_inside,0.5*x_values_inside-0.5*np.sqrt((1-4.*beta)*x_values_inside**2+4*alpha), color='green',linewidth=2)

ax.plot(x_values_inside,0.5*x_values_inside+0.5*np.sqrt(x_values_inside**2-4*(beta*x_values_inside**2-alpha)/(1+beta)), color='green',linewidth=4)
ax.plot(x_values_inside,0.5*x_values_inside-0.5*np.sqrt(x_values_inside**2-4*(beta*x_values_inside**2-alpha)/(1+beta)), color='green',linewidth=4)

#ax.plot(x_values[x_values> kcrt],-0.5*x_values[x_values> kcrt]-0.5*np.sqrt((1+4.*beta)*x_values[x_values> kcrt]**2-4*alpha), color='green',linewidth=2)
#ax.plot(x_values[x_values< -kcrt],-0.5*x_values[x_values<-kcrt]+0.5*np.sqrt((1+4.*beta)*x_values[x_values<-kcrt]**2-4*alpha), color='green',linewidth=2)

#ax.plot(x_values[x_values> kcrt],-0.5*x_values[x_values> kcrt]-0.5*np.sqrt(x_values[x_values> kcrt]**2+4*(beta*x_values[x_values> kcrt]**2-alpha)/(1+beta)), color='green',linewidth=2)
#ax.plot(x_values[x_values< -kcrt],-0.5*x_values[x_values<-kcrt]+0.5*np.sqrt(x_values[x_values< -kcrt]**2+4*(beta*x_values[x_values< -kcrt]**2-alpha)/(1+beta)), color='green',linewidth=2)

x_values_outside_left=x_values[x_values< -kcrt]
x_values_outside_right=x_values[x_values> kcrt]
x_values_outside=np.append(x_values_outside_left,x_values_outside_right)

"""lamb_p=(-1/(2*beta))+np.sqrt(1+4*(x_values_outside**2)*(beta**2)-4*beta*alpha)/(2*beta)
lamb_m=(-1/(2*beta))-np.sqrt(1+4*(x_values_outside**2)*(beta**2)-4*beta*alpha)/(2*beta)
f1_p=hyp.Hypergeometric2F1(a=lamb_p/2,b=0.5+lamb_p/2,c=1+(1/(2*beta))+lamb_p,z=1,n=10)
f1_m=hyp.Hypergeometric2F1(a=-(1/(2*beta))-lamb_m/2,b=0.5-(1/(2*beta))-lamb_m/2,c=1-(1/(2*beta))-lamb_p,z=1,n=10)
w=-1/(2*1)*((beta*x_values_outside**2-alpha)+((1+beta)/(1-beta))*(lamb_m*(1+beta*lamb_m)*(f1_m/(f1_p+f1_m))+lamb_p*(1+beta*lamb_p)*(f1_p/(f1_p+f1_m))))
ax.plot(x_values_outside_left,-x_values_outside_left/2+0.5*np.sqrt(x_values_outside_left**2-4*w[x_values_outside< -kcrt]), color='green',linewidth=2)
ax.plot(x_values_outside_right,-x_values_outside_right/2-0.5*np.sqrt(x_values_outside_right**2-4*w[x_values_outside> kcrt]), color='green',linewidth=2)"""

ax.plot(x_values_outside_left,-0.5*x_values_outside_left+0.5*np.sqrt(x_values_outside_left**2+4*(beta*x_values_outside_left**2-alpha)/(1-beta)), color='green',linewidth=4)
ax.plot(x_values_outside_right,-0.5*x_values_outside_right-0.5*np.sqrt(x_values_outside_right**2+4*(beta*x_values_outside_right**2-alpha)/(1-beta)), color='green',linewidth=4)

antiyanai_left=[]
antiyanai_left_k=[]
antiyanai_right=[]
antiyanai_right_k=[]

"""for k in x_values_outside:
    #lamb=(1-np.sqrt(1**2+4*(k**2)*(beta**3)-4*(beta**2)*alpha))/(2*beta**2)
    lamb=(2/(1*beta))*(-1+np.sqrt(1+4*(k**2)*(beta**2)-4*beta*alpha))
    f1=hyp.Hypergeometric2F1(a=lamb/2,b=0.5+lamb/2,c=1+(1/(2*beta))+lamb,z=1,n=100)
    f2=f1
    f3=hyp.Hypergeometric2F1(a=lamb/2,b=1.5+lamb/2,c=2+(1/(2*beta))+lamb,z=1,n=100)
    w1=f2*((k**2)*beta+lamb+beta*lamb-alpha)
    w2=((beta*lamb*(1+beta)*(1+lamb))/(1+2*beta+2*beta*lamb))*f3
    disp_up=-0.5*k+(1/(2*f1))*np.sqrt(f1*(f1*(k**2)-2*(w1+w2)))
    disp_down=-0.5*k-(1/(2*f1))*np.sqrt(f1*(f1*(k**2)-2*(w1+w2)))
    if (k<0) and (disp_up>0):
        antiyanai_left_k.append(k)
        antiyanai_left.append(disp_up)
    if (k>0) and (disp_down<0):
        antiyanai_right_k.append(k)
        antiyanai_right.append(disp_down)"""

ax.plot(antiyanai_left_k,antiyanai_left, color='green',linewidth=4)
ax.plot(antiyanai_right_k,antiyanai_right, color='green',linewidth=4)

ax.plot(x_values[x_values> np.sqrt(alpha/beta)],-x_values[x_values> np.sqrt(alpha/beta)], color='red',linewidth=4)
ax.plot(x_values[x_values<-np.sqrt(alpha/beta)],-x_values[x_values< -np.sqrt(alpha/beta)], color='red',linewidth=4)

ax.plot(x_values, np.sqrt(x_values**2 + alpha**2*(1-(beta/alpha)*x_values**2)**2), color='black',linestyle="dashed",linewidth=5)
ax.plot(x_values, -np.sqrt(x_values**2 + alpha**2*(1-(beta/alpha)*x_values**2)**2), color='black',linestyle="dashed",linewidth=5)
ax.plot(x_values, 0*x_values, color='black',linewidth=5,linestyle='dashed')

ax.fill_between(x_values, np.sqrt(x_values**2 + alpha**2*(1-(beta/alpha)*x_values**2)**2), tol, color='lightgrey', alpha=1.)  # alpha controls the transparency
ax.fill_between(x_values, -np.sqrt(x_values**2 + alpha**2*(1-(beta/alpha)*x_values**2)**2), -tol, color='lightgrey', alpha=1.)  # alpha controls the transparency
#ax.text(0.5, 0.75, f"β:{beta}", transform=ax.transAxes, ha='center', va='center', fontsize=12, color='red')

plt.text(5,1.0,"$\mathcal{C}_0$=0",fontsize=30,color="black",weight="bold",zorder=6,fontproperties=prop)
plt.text(-2.5,-6.5,"$\mathcal{C}_-$=-2",fontsize=30,color="black",weight="bold",zorder=6,fontproperties=prop)
plt.text(-2,5,"$\mathcal{C}_+$=2",fontsize=30,color="black",weight="bold",zorder=6,fontproperties=prop)
plt.tight_layout()
plt.savefig(f"./tanh_with_alpha_{alpha}_odd_{beta}.png")
plt.show()


