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


#parameters
xmax=3
xmin=-xmax
ymax=3
ymin=-ymax

Lx=xmax-xmin
Ly=ymax-ymin
Nx=160
Ny=160
dtype = np.float64
stop_sim_time = 0.01
timestepper = d3.RK443
max_timestep = 1e-5

print("Parameters set")

#Constants
S=1
n0_value=1
omega_B=0.0000001
eps=0.5
odd_visc=0 #0 for inviscid case

print("Constants set")

#Bases
coords=d3.CartesianCoordinates("x","y")
dist=d3.Distributor(coords,dtype=dtype)
xbasis=d3.RealFourier(coords["x"],size=Nx,bounds=(xmin,xmax))
ybasis=d3.RealFourier(coords["y"],size=Ny,bounds=(ymin,ymax))

print("Bases and coordinates defined")

#Fields
x, y = dist.local_grids(xbasis, ybasis)
n = dist.Field(name='n', bases=(xbasis, ybasis))

vel = dist.VectorField(coords,name='vel', bases=(xbasis, ybasis))
ex,ey=coords.unit_vector_fields(dist)
u = dist.Field(name='u', bases=(xbasis, ybasis))
v = dist.Field(name='v', bases=(xbasis, ybasis))

mag_field=dist.Field(bases=(xbasis, ybasis))
odd=dist.Field(name='odd', bases=(xbasis,ybasis))
#Regular transition
mag_field["g"]=ini.TanhTransition(x,y,omega_B=omega_B,eps=eps)
odd["g"]=ini.TanhTransition(x,y,omega_B=odd_visc,eps=eps)

#Transition with "rock"
#mag_field["g"]=ini.TanhTransitionwithGauss(x,y,omega_B=omega_B,eps=eps,A=1,sigma=0.05,dy=0.1)
#odd["g"]=ini.TanhTransitionwithGauss(x,y,omega_B=odd_visc,eps=eps,A=1,sigma=0.1,dy=0.15)
#Transition with rock, more simple
#mag_field["g"]=ini.TanhTranistionwithExp(x,y,omega_B=omega_B,eps=eps,A=0.25,R=0.005)
#odd["g"]=ini.TanhTranistionwithExp(x,y,omega_B=odd_visc,eps=eps,A=0.25,R=0.005)

Sn=dist.Field(name='Sn', bases=(xbasis))
Sn["g"]=(S**2)/n0_value
n0=dist.Field(name="n0",bases=(xbasis))
n0["g"]=n0_value

print("Fields defined")

#Starting conditions
starting_time=datetime.datetime.now()
start_instant=time.time()
print("Starting time: "+ str(starting_time))

#Make new directory
directory="simulations/sim_"+str(starting_time.day)+"_"+str(starting_time.month)+"_"+str(starting_time.year)+"_"+str(starting_time.hour)+"_"+str(starting_time.minute)+"_"+str(starting_time.second)
os.mkdir(directory)

#Write parameters report
with open(directory+"/var_report.txt","w") as f:
    f.write("xmax\txmin\tymax\tymin\tLx\tLy\tNx\tNy\ttime\tdt\tS\tn0\tomega_B\teps\todd_visc\n")
    f.write(str(xmax)+"\t"+str(xmin)+"\t"+str(ymax)+"\t"+str(ymin)+"\t"+str(Lx)+"\t"+str(Ly)+"\t"+str(Nx)+"\t"+str(Ny)+"\t"+str(stop_sim_time)+"\t"+str(max_timestep)+"\t"+str(S)+"\t"+str(n0_value)+"\t"+str(omega_B)+"\t"+str(eps)+"\t"+str(odd_visc))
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
problem=d3.IVP([n,u,v],namespace=locals())
problem.add_equation("dt(n) + n0*dx(u)+ n0*dy(v) = 0")
problem.add_equation("dt(u) + Sn*dx(n) - mag_field*(v) - odd*lap(v)= 0")
problem.add_equation("dt(v) + Sn*dy(n) + mag_field*(u) + odd*lap(u)= 0")

print("Problem defined")

# Solver
solver = problem.build_solver(timestepper)
solver.stop_sim_time = stop_sim_time

print("Solver created")

#Initial Conditions-----------------------------------------------------------------------

#Random distribution
#n.fill_random('g', seed=42,distribution="normal",scale=1)

#Plane wave at left
#n["g"][0]=n0_value

#Gaussians
#n["g"]=ini.StandingGaussian(x,y,n0=n0_value,sigma=0.1,x0=xmin*2/3,y0=0)[0]
#u["g"]=ini.StandingGaussian(x,y,n0=n0_value,sigma=0.1,x0=xmin*2/3,y0=0)[1]
#v["g"]=ini.StandingGaussian(x,y,n0=n0_value,sigma=0.1,x0=xmin*2/3,y0=0)[2]

#n["g"]=ini.StandingGaussian(x,y,n0=n0_value,sigma=0.1,y0=xmin*1/3,x0=0)[0]
#u["g"]=ini.StandingGaussian(x,y,n0=n0_value,sigma=0.1,y0=xmin*1/3,x0=0)[1]
#v["g"]=ini.StandingGaussian(x,y,n0=n0_value,sigma=0.1,y0=xmin*1/3,x0=0)[2]

#n["g"]=n0_value/2*np.exp(-((x-xmin/2)**2+(y)**2)/(2*0.1**2))
#v["g"]=1
#u["g"]=-10
#v["g"][1]=0

#2 Gaussians
#n["g"]=n0_value/2*np.exp(-((x-xmin/2)**2+(y)**2)/(2*0.1**2))+n0_value/2*np.exp(-((x-xmax/2)**2+(y)**2)/(2*0.1**2))

#Gaussian plus wave
#n["g"]=n0_value/2+n0_value/2*np.exp(-((x**2)+(y**2))/(2*1**2))+n0_value/2*np.exp(-((y**2))/(2*0.1**2))

#Fermi distribution (but in space)
#n["g"]=n0_value*2/(np.exp(-100*y)+1)

#Kelvin mode
#n["g"]=ini.KelvinModeInv(x,y,S=S,omega_B=omega_B,eps=eps,k=np.pi/xmax,n0=n0_value,A=1)[0]
#u["g"]=ini.KelvinModeInv(x,y,S=S,omega_B=omega_B,eps=eps,k=np.pi/xmax,n0=n0_value,A=1)[1]

#Upper Yanai mode
#A=1000
#k=np.pi/xmax
#n["g"]=ini.UpperYanaiMode(x,y,S=S,n0=n0_value,omega_B=omega_B,eps=eps,A=A,k=k)[0]
#u["g"]=ini.UpperYanaiMode(x,y,S=S,n0=n0_value,omega_B=omega_B,eps=eps,A=A,k=k)[1]
#v["g"]=ini.UpperYanaiMode(x,y,S=S,n0=n0_value,omega_B=omega_B,eps=eps,A=A,k=k)[2]

#Lower Yanai mode
#A=1000
#k=np.pi/xmax
#n["g"]=ini.LowerYanaiMode(x,y,S=S,n0=n0_value,omega_B=omega_B,eps=eps,A=A,k=k)[0]
#u["g"]=ini.LowerYanaiMode(x,y,S=S,n0=n0_value,omega_B=omega_B,eps=eps,A=A,k=k)[1]
#v["g"]=ini.LowerYanaiMode(x,y,S=S,n0=n0_value,omega_B=omega_B,eps=eps,A=A,k=k)[2]

#Rossby Mode
l=2
mu=1
k=np.pi/xmax
A=1
w=-0.00016475323809487402
n["g"]=ini.RossbyMode(x,y,S=S,n0=n0_value,omega_B=omega_B,eps=eps,A=A,k=k,w=w,l=l,mu=mu)[0]
u["g"]=ini.RossbyMode(x,y,S=S,n0=n0_value,omega_B=omega_B,eps=eps,A=A,k=k,w=w,l=l,mu=mu)[1]
v["g"]=ini.RossbyMode(x,y,S=S,n0=n0_value,omega_B=omega_B,eps=eps,A=A,k=k,w=w,l=l,mu=mu)[2]

#Viscous Kelvin Mode (left-sided)
#A=1
#n["g"]=ini.KelvinModeVisMinus(x,y,S=S,omega_B=omega_B,eps=eps,k=np.pi/xmax,n0=n0_value,A=A,odd=odd_visc)[0]
#u["g"]=ini.KelvinModeVisMinus(x,y,S=S,omega_B=omega_B,eps=eps,k=np.pi/xmax,n0=n0_value,A=A,odd=odd_visc)[1]
#v["g"]=ini.KelvinModeVisMinus(x,y,S=S,omega_B=omega_B,eps=eps,k=np.pi/xmax,n0=n0_value,A=A,odd=odd_visc)[2]

#Viscous Kelvin Mode (right-sided)
#A=1
#n["g"]=ini.KelvinModeVisPlus(x,y,S=S,omega_B=omega_B,eps=eps,k=np.pi/xmax,n0=n0_value,A=A,odd=odd_visc)[0]
#u["g"]=ini.KelvinModeVisPlus(x,y,S=S,omega_B=omega_B,eps=eps,k=np.pi/xmax,n0=n0_value,A=A,odd=odd_visc)[1]
#v["g"]=ini.KelvinModeVisPlus(x,y,S=S,omega_B=omega_B,eps=eps,k=np.pi/xmax,n0=n0_value,A=A,odd=odd_visc)[2]

#Viscous Yanai Mode (left-sided)
#A=1
#n["g"]=ini.YanaiModeVisPlus(x,y,S=S,omega_B=omega_B,eps=eps,k=np.pi/xmax,n0=n0_value,A=A,odd=odd_visc)[0]
#u["g"]=ini.YanaiModeVisPlus(x,y,S=S,omega_B=omega_B,eps=eps,k=np.pi/xmax,n0=n0_value,A=A,odd=odd_visc)[1]
#v["g"]=ini.YanaiModeVisPlus(x,y,S=S,omega_B=omega_B,eps=eps,k=np.pi/xmax,n0=n0_value,A=A,odd=odd_visc)[2]

#Viscous Yanai Mode (right-sided)
#A=1
#n["g"]=ini.YanaiModeVisMinus(x,y,S=S,omega_B=omega_B,eps=eps,k=np.pi/xmax,n0=n0_value,A=A,odd=odd_visc)[0]
#u["g"]=ini.YanaiModeVisMinus(x,y,S=S,omega_B=omega_B,eps=eps,k=np.pi/xmax,n0=n0_value,A=A,odd=odd_visc)[1]
#v["g"]=ini.YanaiModeVisMinus(x,y,S=S,omega_B=omega_B,eps=eps,k=np.pi/xmax,n0=n0_value,A=A,odd=odd_visc)[2]

#Analysis
snapshots = solver.evaluator.add_file_handler(directory+'/snapshots', sim_dt=max_timestep, max_writes=10)
snapshots.add_task(n, name='density')
snapshots.add_task(u, name='velocity in x')
snapshots.add_task(v, name='velocity in y')

#CFL
CFL = d3.CFL(solver, initial_dt=max_timestep, cadence=1, safety=0.2, threshold=0.1,
             max_change=1, min_change=1, max_dt=max_timestep)
CFL.add_velocity(vel)

# Flow properties
#flow = d3.GlobalFlowProperty(solver, cadence=1)

# Main loop
try:
    logger.info('Starting main loop')
    while solver.proceed:
        timestep = CFL.compute_timestep()
        #print("Current time: " + str(CFL.stored_dt) + " of " + str(stop_sim_time))
        solver.step(timestep)
        logger.info('Iteration=%i, Time=%e, dt=%e' %(solver.iteration, solver.sim_time, timestep))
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
#print(files)
counter=0

#Post-simulation output

finish_instant=time.time()
finish_time=datetime.datetime.now()
duration=finish_instant-start_instant
print("Finishing time: "+str(finish_time))
print("Duration: "+str(duration)+" s")


#Simulation Report

with open(directory+"/report.txt","w") as f:
    f.write("Starting time: "+ str(starting_time)+"\n")
    f.write("Finish time: "+str(finish_time)+"\n")
    f.write("Duration= "+str(duration)+" s\n")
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
    f.write("S= "+str(S)+"\n")
    f.write("n0_value= "+str(n0_value)+"\n")
    f.write("omega_B= "+str(omega_B)+"\n")
    f.write("eps= "+str(eps)+"\n")
    f.write("odd_visc= "+str(odd_visc)+"\n")
    f.write("--------------------------Code Script----------------------------\n")

    script_path = "simulator.py"
    output_path = directory+'/report.txt'

    time.sleep(2)

    with open(script_path, 'r') as file:
        script_content = file.read()

    time.sleep(2)

    with open(output_path, 'w') as file:
        file.write(script_content)
    
    f.close()

print("Script and parameters copied to report.txt.")
