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
from scipy.optimize import root
logger = logging.getLogger(__name__)

def disprel_solver(alpha,m,k):
    l=lambda w,k: np.sqrt(0.25+alpha*(alpha-k/w))-0.5
    mu=lambda w,k: np.sqrt(k**2+alpha**2-w**2)
    def equation(k,w): 
        return (l(k,w)-m)**2-mu(k,w)**2
    initial_guesses = np.linspace(-5, 5, 100)  # Scan range
    solutions = []
    tolerance = 1e-5  # for checking uniqueness

    for guess in initial_guesses:
        sol = root(equation, [guess], args=(k,))
        if sol.success:
            omega = sol.x[0]
            # Check if this root is new
            if not any(np.isclose(omega, s, atol=tolerance) for s in solutions):
                solutions.append(omega)

    """print("Found solutions:")
    for omega in solutions:
        print(omega)"""

    return solutions

def full_disprel_solver(alpha,m):
    points=[]
    ks=np.linspace(-5,5,100)
    kvalues=[]
    for k in ks:
        omegas=disprel_solver(3,0,np.pi/6)
        points.append(disprel_solver(3,0,k)[0])
        points.append(disprel_solver(3,0,k)[1])
        points.append(disprel_solver(3,0,k)[2])
        kvalues.append(k)
        kvalues.append(k)
        kvalues.append(k)

    """print(len(points))
    print(len(kvalues))

    plt.scatter(kvalues,points)
    plt.show()
    plt.close()"""

    return kvalues,points

def edge_disprel_solver(omega_B=1,S=1,eps=1,k=1,m=1):

    c2=lambda w,k:(omega_B**2)/(4*S**2*eps**2)-k*omega_B/(16*w*eps**3)
    c1=lambda w,k:(omega_B**2)/(4*S**2*eps)
    c0=lambda w,k:k**2-(w**2)/S**2+k*omega_B/(4*w*eps)+(omega_B**2)/(4*S**2)

    def equation(k,w): 
        #return c0(w,k)-(c1(w,k))**2/(4*c2(w,k))+(2*m+1)*c2(w,k)**2
        return m-((c1(w,k))**2-4*c0(w,k)*c2(w,k))/(8*c2(w,k)*np.sqrt(c2(w,k)))
    initial_guesses = np.linspace(-6, 6, 100)  # Scan range
    solutions = []
    tolerance = 1e-5  # for checking uniqueness

    for guess in initial_guesses:
        sol = root(equation, [guess], args=(k,))
        if sol.success:
            omega = sol.x[0]
            #print(omega)
            # Check if this root is new
            if not any(np.isclose(omega, s, atol=tolerance) for s in solutions):
                solutions.append(omega)

    print("Found solutions:")
    for omega in solutions:
        print(omega)

    return solutions