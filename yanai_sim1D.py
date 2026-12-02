"""
Minimal Dedalus3 example implementing:
    dt n + C1 * dx(n) + C2 * (K * n) + n * dx(n) = 0

where K(x) = A * K1(|x|)/|x| (K1 = modified Bessel K of order 1),
and (K * n) is applied by multiplying n's Fourier coefficients by Khat(k).
"""
import dedalus.public as d3
import logging
import os
import datetime
import time
import h5py
from PIL import Image
import legendre_polys as leg
import init_conds as ini
import numpy as np
from scipy.special import k1
from scipy.fft import fft, fftfreq, fftshift, ifftshift
from scipy.interpolate import interp1d
logger = logging.getLogger(__name__)

adaptative_mode=0

# -----------------------
# Parameters / grid
# -----------------------    
Lx = 20.0          # domain length
Nx = 10000            # number of Fourier modes / grid points (choose even)
alpha=5.0           # parameter in kernel
A = 1j*np.pi**1.5*np.sqrt(alpha)             # amplitude of kernel K(x) = A * K1(|x|)/|x|
C1 = np.sqrt(np.pi/2)            # constant multiplying dx(n)
C2 = 1.0            # constant multiplying (K * n)
visc=1e-5
dt = 0.001
stop_time = 20.0
writes=100

# -----------------------
# Dedalus domain
# -----------------------
coords = d3.CartesianCoordinates('x')
xbasis = d3.RealFourier(coords['x'], size=Nx, bounds=(0, Lx))
dist = d3.Distributor(coords, dtype=np.float64)
x_field = dist.Field(name='x', bases=xbasis)  # used to get local grid
n = dist.Field(name='n', bases=xbasis)
#visc=dist.Field(name='visc', bases=xbasis)
timestepper = d3.RK443

#Starting conditions
starting_time=datetime.datetime.now()
start_instant=time.time()
print("Starting time: "+ str(starting_time))

#Make new directory
directory="simulations_yanai/sim_"+str(starting_time.year)+"_"+str(starting_time.month)+"_"+str(starting_time.day)+"_"+str(starting_time.hour)+"_"+str(starting_time.minute)+"_"+str(starting_time.second)
os.mkdir(directory)

#Write parameters report
with open(directory+"/var_report.txt","w") as f:
    f.write("Lx\tNx\ttime\tdt\twrites\talpha\n")
    f.write(str(Lx)+"\t"+str(Nx)+"\t"+str(stop_time)+"\t"+str(dt)+"\t"+str(writes)+"\t"+str(alpha))
    f.close()

# get local physical grid for initial condition
x_local = dist.local_grids(xbasis)[0]

# -----------------------
# Precompute kernel and its Fourier multiplier on a matching FFT grid
# -----------------------
# Build a global real-space grid consistent with Nx and Lx, centered at zero
# We'll create values in [-Lx/2, Lx/2) to compute an FFT with standard convention.
x_fft = np.linspace(-Lx/2, Lx/2, Nx, endpoint=False)
dx = x_fft[1] - x_fft[0]

# Kernel in real space: K(x) = A * K1(|x|) / |x|
# Regularize at x=0 using the limit behaviour: as r->0, K1(r) ~ 1/r so K1(r)/r ~ 1/r^2 diverges.
# But physically, your kernel must be integrable; if you already have a regularized kernel
# replace the following with that expression. Here we set a finite value at x=0 by limit.
# Ensure r is a *real* float array
r = np.abs(x_fft).astype(np.float64)

# Allocate Kx as real array
Kx = np.empty_like(r, dtype=np.float64)

# Mask for nonzero radii
mask = r > 0

# Compute the kernel safely
Kx[mask] = A * k1(r[mask]) / r[mask]

# Regularize near r=0 using the analytic small-r limit of K1(r)/r
# As r -> 0, K1(r) ~ 1/r + O(r ln r), so K1(r)/r ~ 1/r^2 — singular.
# If your analytic simplification removed the singularity, pick a finite constant.
# Here we’ll just set it to the same order as neighboring points for numerical stability:
if np.any(mask):
    Kx[~mask] = Kx[mask].max()
else:
    Kx[~mask] = 0.0

# Shift to FFT convention: FFT expects array with x=0 at index 0; we have centered grid so ifftshift
Kx_forfft = ifftshift(Kx)    # move zero to index 0
# Compute FFT -> multiply later with Fourier coefficients
Khat_full = fft(Kx_forfft) * dx      # scale by dx to approximate continuous FT
# Build the corresponding physical frequencies k = 2π * freq
freqs = fftfreq(Nx, d=dx)   # cycles per unit length
k_full = 2.0 * np.pi * freqs
k_full = fftshift(k_full)   # shift so that ordering matches fftshifted view if needed
Khat_full = fftshift(Khat_full)  # shift Khat so it corresponds to k_full ordering

# -----------------------
# Map Khat onto Dedalus local wavenumbers
# -----------------------
# Dedalus expects spectral coefficients indexed by its own local_wavenumbers (in increasing order).
kx_local = xbasis.wavenumbers

# Interpolate the shifted Khat onto Dedalus kx locations
# We take the real part (kernel is even => Khat is real), but keep complex to be safe.
interp = interp1d(k_full, Khat_full, kind='cubic', bounds_error=False, fill_value=(Khat_full[0], Khat_full[-1]))
Khat_on_dedalus = interp(kx_local)

# If you expect Khat to be real and even, force tiny imaginary noise to zero:
Khat_on_dedalus = Khat_on_dedalus.astype(np.float64)

# Optional: ensure k=0 has a sensible finite value (interpolation may give something odd)
# Find index in kx_local closest to zero:
i0 = np.argmin(np.abs(kx_local))
Khat_on_dedalus[i0] = np.real(Khat_on_dedalus[i0])

# -----------------------
# Define a helper that returns C2 * (K * f) as a Dedalus field
# -----------------------
def Kconv(f):
    """Return a new field equal to C2 * (K * f) computed via multiplication in Fourier space."""
    out = dist.Field(bases=xbasis)
    # f['c'] gives spectral coefficients on Dedalus' ordering; multiply by precomputed Khat
    out['c'] = C2 * Khat_on_dedalus * f['c']
    return out

# derivative helper (Dedalus operator)
def dx_field(f):
    return d3.Differentiate(f, coords['x'])

lap = lambda A: dx(dx(A))

# -----------------------
# Build the IVP
# -----------------------
# Expose objects into namespace for Dedalus' parser
namespace = {
    'n'     : n,
    'dx'    : dx_field,
    'Kconv' : Kconv,
    'C1'    : C1,
    'visc'  : visc
    # note: C2 is embedded in Kconv
}

problem = d3.IVP([n], namespace=namespace)
# The parser can't directly call our python dx_field inside the string; create expression using symbolic
# Dedalus accepts function calls if they exist in namespace, but simpler is to add an eqn with dt(n) as follows:
# We'll use a lambda-like approach by adding the equation in python form:
# Because Dedalus string parser doesn't accept our Kconv(...) inline, we'll register a small wrapper:
problem.add_equation("dt(n) + C1*dx(n) + visc*lap(n) = -Kconv(n) - n*dx(n)")

# -----------------------
# Build solver & initial condition
# -----------------------
solver = problem.build_solver(timestepper)
solver.stop_sim_time = stop_time

# initial condition: a localized bump
"""amp=1.0
n['g'] = amp * np.cos((x_local-Lx/2)*5.0*np.pi/Lx)*(-1/2)*(-1+np.tanh((x_local-Lx/2+2)/0.001)*np.tanh((x_local-Lx/2-2)/0.001))"""

"""amp=1.0
n['g']=amp*np.sin(x_local*6.0*np.pi/(Lx))"""

amp=1.0
n['g']=amp*np.sin(x_local*6.0*np.pi/(Lx))*(1/2)*(np.tanh((x_local-Lx/3)/0.001)-1)

if adaptative_mode==0:
    CFL = d3.CFL(solver, initial_dt=dt, cadence=1, safety=0.2, threshold=0.1, max_change=1, min_change=1, max_dt=dt)
    #CFL = d3.CFL(solver, initial_dt=max_timestep, cadence=1, safety=0.5, threshold=0.05, max_change=1.5, min_change=0.5, max_dt=max_timestep)
else:
    CFL=d3.CFL(solver, initial_dt=dt, cadence=1,max_dt=dt)
    
#CFL.add_velocity(n)

#Analysis
snapshots = solver.evaluator.add_file_handler(directory+'/snapshots', sim_dt=dt, max_writes=writes)
snapshots.add_task(n, name='density')
# -----------------------
# Time stepping loop
# -----------------------
t = 0.0
while solver.proceed:
    #timestep = CFL.compute_timestep()
    timestep = dt
    #print("Current time: " + str(CFL.stored_dt) + " of " + str(stop_sim_time))
    solver.step(timestep)
    logger.info('Iteration=%i, Time=%e, dt=%e' %(solver.iteration, solver.sim_time, timestep))
    #times.append(solver.sim_time)
    if np.isnan(n['g']).any(): #Automatic stop if NaNs detected (aka, the simulation numerically exploded)
        print(f"NaNs detected in density field at iteration {solver.iteration}. Simulation was killed")
        #solver.stop_event.set()
        break
        #print(solver.state)

# After the run, n['g'] contains the final physical-space solution.
print("Done. final time:", solver.sim_time)

#Snapshot storage
directory_path = directory+'/snapshots'
os.mkdir(directory+"/plots")
files = os.listdir(directory_path)
files=sorted(files)

#Post-simulation output
finish_instant=time.time()
finish_time=datetime.datetime.now()
duration=finish_instant-start_instant
duration_hours= duration//3600
duration_minutes= (duration%3600)//60
duration_seconds= duration%60
print("Finishing time: "+str(finish_time))
print("Duration: "+str(duration_hours)+" h "+str(duration_minutes)+" m "+str(duration_seconds)+" s")

#Simulation Report
with open(directory+"/report.txt","w") as f:
    f.write("Starting time: "+ str(starting_time)+"\n")
    f.write("Finish time: "+str(finish_time)+"\n")
    f.write("Duration= "+str(duration)+" s\n")
    """
    f.write("---------------------------Parameters----------------------------\n")
    f.write("xmax= "+str(xmax)+"\n")
    f.write("xmin= "+str(xmin)+"\n")
    f.write("ymax= "+str(ymax)+"\n")
    f.write("ymin= "+str(ymin)+"\n")
    f.write("Lx= "+str(Lx)+"\n")
    f.write("Ly= "+str(Ly)+"\n")
    f.write("Nx= "+str(Nx)+"\n")
    f.write("Ny= "+str(Ny)+"\n")
    f.write("stop_sim_time= "+str(stop_sim_time)+"\n")
    f.write("max_timestep= "+str(max_timestep)+"\n")
    f.write("---------------------------Constants-----------------------------\n")
    f.write("alpha= "+str(alpha)+"\n")
    f.write("beta= "+str(beta)+"\n")
    f.write("odd_visc= "+str(odd_visc)+"\n")"""
    f.write("--------------------------Code Script----------------------------\n")

    script_path = "yanai_sim1D.py"
    output_path = directory+'/report.txt'

    time.sleep(2)

    with open(script_path, 'r') as file:
        script_content = file.read()

    time.sleep(2)

    with open(output_path, 'w') as file:
        file.write(script_content)
    
    f.close()

print("Script and parameters copied to report.txt.")


