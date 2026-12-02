import numpy as np
import matplotlib.pyplot as plt
import dedalus.public as d3
import logging
import os
import datetime
import time
import h5py
from PIL import Image
import legendre_polys as leg
import init_conds as ini
logger = logging.getLogger(__name__)

# Adaptative time-stepping
adaptative_mode=1

#Boundary conditions
set_fields_to_zero_at_yedges=1
set_fields_to_zero_at_xedges=0

#Parameters
xmax=20.0
xmin=-xmax
ymax=20.0
ymin=-ymax

Lx=xmax-xmin
Ly=ymax-ymin
Nx=200
Ny=200
dtype = np.float64
stop_sim_time = 20
timestepper = d3.RK443
max_timestep = 1e-2
max_writes=10

print("Parameters set")

#Constants
alpha=3.0
odd_visc=0.0 #0 for inviscid case
beta=odd_visc*alpha

#Bases
coords=d3.CartesianCoordinates("x","y")
dist=d3.Distributor(coords,dtype=dtype)
xbasis=d3.RealFourier(coords["x"],size=Nx,bounds=(xmin,xmax))
ybasis=d3.RealFourier(coords["y"],size=Ny,bounds=(ymin,ymax))
"""xbasis=d3.Chebyshev(coords["x"],size=Nx,bounds=(xmin,xmax))
ybasis=d3.Chebyshev(coords["y"],size=Ny,bounds=(ymin,ymax))"""

print("Bases and coordinates defined")

#Fields
x, y = dist.local_grids(xbasis, ybasis)
n = dist.Field(name='n', bases=(xbasis, ybasis))

vel = dist.VectorField(coords,name='vel', bases=(xbasis, ybasis))
ex,ey=coords.unit_vector_fields(dist)
u = dist.Field(name='u', bases=(xbasis, ybasis))
v = dist.Field(name='v', bases=(xbasis, ybasis))


mag_field=dist.Field(bases=(xbasis,ybasis))
odd=dist.Field(name='odd', bases=(xbasis,ybasis))
#Regular transition
mag_field["g"]=ini.TanhTransition(x,y,omega_B=alpha,eps=1)
odd["g"]=ini.TanhTransition(x,y,omega_B=odd_visc,eps=1)

print("Fields defined")

#Starting conditions
starting_time=datetime.datetime.now()
start_instant=time.time()
print("Starting time: "+ str(starting_time))

#Make new directory
directory="simulations_nl/sim_"+str(starting_time.year)+"_"+str(starting_time.month)+"_"+str(starting_time.day)+"_"+str(starting_time.hour)+"_"+str(starting_time.minute)+"_"+str(starting_time.second)
os.mkdir(directory)

#Write parameters report
with open(directory+"/var_report.txt","w") as f:
    f.write("xmax\txmin\tymax\tymin\tLx\tLy\tNx\tNy\ttime\tdt\twrites\talpha\tbeta\todd_visc\n")
    f.write(str(xmax)+"\t"+str(xmin)+"\t"+str(ymax)+"\t"+str(ymin)+"\t"+str(Lx)+"\t"+str(Ly)+"\t"+str(Nx)+"\t"+str(Ny)+"\t"+str(stop_sim_time)+"\t"+str(max_timestep)+"\t"+str(max_writes)+"\t"+str(alpha)+"\t"+str(beta)+"\t"+str(odd_visc))
    f.close()

print("Parameters report created")

#Substitutions
dx = lambda A: d3.Differentiate(A, coords['x'])
dy = lambda A: d3.Differentiate(A, coords['y'])
dt = lambda A: d3.TimeDerivative(A)
div = lambda A: d3.Divergence(A)
grad = lambda A: d3.Gradient(A)
lap = lambda A: dx(dx(A))+dy(dy(A))

#Problem
"""problem=d3.IVP([n,u,v],namespace=locals())
problem.add_equation("dt(n) + dx(u) + dy(v) = -u*(dx(n)+dy(v))-u*dx(n)-v*dy(n)")
problem.add_equation("dt(u) + dx(n) - mag_field*(v) - odd*lap(v)= -u*dx(u)-v*dy(u)")
problem.add_equation("dt(v) + dy(n) + mag_field*(u) + odd*lap(u)= -u*dx(v)-v*dy(v)")"""
problem=d3.IVP([n,vel],namespace=locals())
"""problem.add_equation("dt(n) + dx(vel@ex) + dy(vel@ey) = -vel@ex*(dx(n)+dy(vel@ey))-vel@ex*dx(n)-vel@ey*dy(n)")
problem.add_equation("dt(vel@ex) + dx(n) - mag_field*(vel@ey) - odd*lap(vel@ey)= -vel@ex*dx(vel@ex)-vel@ey*dy(vel@ex)")
problem.add_equation("dt(vel@ey) + dy(n) + mag_field*(vel@ex) + odd*lap(vel@ex)= -vel@ex*dx(vel@ey)-vel@ey*dy(vel@ey)")"""

problem.add_equation("dt(n) + dx(vel@ex) + dy(vel@ey) = -n*(dx(vel@ex)+dy(vel@ey))-vel@ex*dx(n)-vel@ey*dy(n)")
problem.add_equation("dt(vel@ex) + dx(n) - mag_field*(vel@ey) - odd*lap(vel@ey)= -vel@ex*dx(vel@ex)-vel@ey*dy(vel@ex)")
problem.add_equation("dt(vel@ey) + dy(n) + mag_field*(vel@ex) + odd*lap(vel@ex)= -vel@ex*dx(vel@ey)-vel@ey*dy(vel@ey)")

print("Problem defined")

# Solver
solver = problem.build_solver(timestepper)
solver.stop_sim_time = stop_sim_time

print("Solver created")

#Initial Conditions-----------------------------------------------------------------------

#Kelvin mode
"""A=1e-1
n["g"]=ini.KelvinModeInv(x,y,S=1,omega_B=alpha,eps=1,k=2*np.pi/(xmax),n0=1,A=A)[0]
vel["g"][0]=ini.KelvinModeInv(x,y,S=1,omega_B=alpha,eps=1,k=2*np.pi/(xmax),n0=1,A=A)[1]
vel["g"][1]=ini.KelvinModeInv(x,y,S=1,omega_B=alpha,eps=1,k=2*np.pi/(xmax),n0=1,A=A)[2]"""

#Upper Yanai mode
"""A=1e-3
k=2*np.pi/xmax
#w=1.87419
n["g"]=ini.UpperYanaiMode(x,y,S=1,n0=1,omega_B=alpha,eps=1,A=A,k=k)[0]
vel["g"][0]=ini.UpperYanaiMode(x,y,S=1,n0=1,omega_B=alpha,eps=1,A=A,k=k)[1]
vel["g"][1]=ini.UpperYanaiMode(x,y,S=1,n0=1,omega_B=alpha,eps=1,A=A,k=k)[2]
"""
#Lower Yanai mode
"""A=0.1
k=np.pi/xmax
#w=1.87419
n["g"]=ini.LowerYanaiMode(x,y,S=1,n0=1,omega_B=alpha,eps=1,A=A,k=k)[0]
u["g"]=ini.LowerYanaiMode(x,y,S=1,n0=1,omega_B=alpha,eps=1,A=A,k=k)[1]
v["g"]=ini.LowerYanaiMode(x,y,S=1,n0=1,omega_B=alpha,eps=1,A=A,k=k)[2]"""

#Gaussian
"""n["g"]=ini.StandingGaussian(x,y,n0=1,sigma=2.0,y0=0,x0=0)[0]
vel["g"][0]=ini.StandingGaussian(x,y,n0=1,sigma=2.0,y0=0,x0=0)[1]
vel["g"][1]=ini.StandingGaussian(x,y,n0=1,sigma=2.0,y0=0,x0=0)[2]"""

#Kelvin Lobe
"""n["g"]=ini.KelvinModeInvLobe(x,y,n0=1,omega_B=alpha,eps=1,A=1,k=10*np.pi/(xmax),shift=0.*xmin)[0]
vel["g"][0]=ini.KelvinModeInvLobe(x,y,n0=1,omega_B=alpha,eps=1,A=1,k=10*np.pi/(xmax),shift=0.*xmin)[1]
vel["g"][1]=ini.KelvinModeInvLobe(x,y,n0=1,omega_B=alpha,eps=1,A=1,k=10*np.pi/(xmax),shift=0.*xmin)[2]"""

#Kelvin Slab
"""n["g"]=ini.KelvinModeInvSlab(x,y,n0=1,omega_B=alpha,eps=1,A=1,k=np.pi/(xmax))[0]
vel["g"][0]=ini.KelvinModeInvSlab(x,y,n0=1,omega_B=alpha,eps=1,A=1,k=np.pi/(xmax))[1]
vel["g"][1]=ini.KelvinModeInvSlab(x,y,n0=1,omega_B=alpha,eps=1,A=1,k=np.pi/(xmax))[2]"""

#Upper Yanai Lobe
"""n["g"]=ini.UpperYanaiModeLobe(x,y,n0=1,omega_B=alpha,eps=1,A=1,k=10*np.pi/(xmax),shift=0.*xmin)[0]
vel["g"][0]=ini.UpperYanaiModeLobe(x,y,n0=1,omega_B=alpha,eps=1,A=1,k=10*np.pi/(xmax),shift=0.*xmin)[1]
vel["g"][1]=ini.UpperYanaiModeLobe(x,y,n0=1,omega_B=alpha,eps=1,A=1,k=10*np.pi/(xmax),shift=0.*xmin)[2]"""

#Lower Yanai Lobe
"""n["g"]=ini.LowerYanaiModeLobe(x,y,n0=1,omega_B=alpha,eps=1,A=1,k=10*np.pi/(xmax),shift=0.*xmin)[0]
vel["g"][0]=ini.LowerYanaiModeLobe(x,y,n0=1,omega_B=alpha,eps=1,A=1,k=10*np.pi/(xmax),shift=0.*xmin)[1]
vel["g"][1]=ini.LowerYanaiModeLobe(x,y,n0=1,omega_B=alpha,eps=1,A=1,k=10*np.pi/(xmax),shift=0.*xmin)[2]"""

#Shock Wave Front
A=1
n["g"]=ini.ShockWave(x,y,S=1,n0=1,omega_B=alpha,eps=1,A=A,a=2*np.pi,b=100)[0]
vel["g"][0]=ini.ShockWave(x,y,S=1,n0=1,omega_B=alpha,eps=1,A=A,a=2*np.pi,b=100)[1]
vel["g"][1]=ini.ShockWave(x,y,S=1,n0=1,omega_B=alpha,eps=1,A=A,a=2*np.pi,b=100)[2]

#Shock Wave Front
"""A=1
n["g"]=ini.FullShockWave(x,y,S=1,n0=1,omega_B=alpha,eps=1,A=A,a=2*np.pi,b=100)[0]
vel["g"][0]=ini.FullShockWave(x,y,S=1,n0=1,omega_B=alpha,eps=1,A=A,a=2*np.pi,b=100)[1]
vel["g"][1]=ini.FullShockWave(x,y,S=1,n0=1,omega_B=alpha,eps=1,A=A,a=2*np.pi,b=100)[2]
"""
#Analysis
snapshots = solver.evaluator.add_file_handler(directory+'/snapshots', sim_dt=max_timestep, max_writes=max_writes)
snapshots.add_task(n, name='density')
snapshots.add_task(vel@ex, name='velocity in x')
snapshots.add_task(vel@ey, name='velocity in y')
#snapshots.add_task(vel, name='velocity')

#CFL
if adaptative_mode==0:
    CFL = d3.CFL(solver, initial_dt=max_timestep, cadence=1, safety=0.2, threshold=0.1, max_change=1, min_change=1, max_dt=max_timestep)
    #CFL = d3.CFL(solver, initial_dt=max_timestep, cadence=1, safety=0.5, threshold=0.05, max_change=1.5, min_change=0.5, max_dt=max_timestep)
else:
    CFL=d3.CFL(solver, initial_dt=max_timestep, cadence=1,max_dt=max_timestep)
    
CFL.add_velocity(vel)
#CFL.add_velocity(v)
#times=[]

# Main loop
try:
    logger.info('Starting main loop')
    while solver.proceed:
        if set_fields_to_zero_at_yedges!=0:
            n['g'][:, 0] = 0  # Enforce zero at min y
            n['g'][:, -1] = 0  # Enforce zero at max y
            u['g'][:, 0] = 0  # Enforce zero at min y
            u['g'][:, -1] = 0  # Enforce zero at max y
            v['g'][:, 0] = 0  # Enforce zero at min y
            v['g'][:, -1] = 0  # Enforce zero at max y
        if set_fields_to_zero_at_xedges!=0:
            n['g'][0,:] = 0  # Enforce zero at min x
            n['g'][-1,:] = 0  # Enforce zero at max x
            u['g'][0,:] = 0  # Enforce zero at min x
            u['g'][-1,:] = 0  # Enforce zero at max x
            v['g'][0,:] = 0  # Enforce zero at min x
            v['g'][-1,:] = 0  # Enforce zero at max x
        timestep = CFL.compute_timestep()
        #print("Current time: " + str(CFL.stored_dt) + " of " + str(stop_sim_time))
        solver.step(timestep)
        logger.info('Iteration=%i, Time=%e, dt=%e' %(solver.iteration, solver.sim_time, timestep))
        #times.append(solver.sim_time)
        if np.isnan(n['g']).any(): #Automatic stop if NaNs detected (aka, the simulation numerically exploded)
            print(f"NaNs detected in density field at iteration {solver.iteration}. Simulation was killed")
            #solver.stop_event.set()
            break
        #print(solver.state)
except:
    logger.error('Exception raised, triggering end of main loop.')
    raise
finally:
    solver.log_stats()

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

    script_path = "simulator_nonlin.py"
    output_path = directory+'/report.txt'

    time.sleep(2)

    with open(script_path, 'r') as file:
        script_content = file.read()

    time.sleep(2)

    with open(output_path, 'w') as file:
        file.write(script_content)
    
    f.close()

print("Script and parameters copied to report.txt.")

