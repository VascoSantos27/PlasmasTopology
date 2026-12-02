import legendre_polys as leg
import hypergeom_series as hyp
import numpy as np
import scipy
import lin_disprel_solver as ld
import h5py
from scipy.interpolate import interp1d


#Transition------------------------------------------------------------------------------------------------------------------------------------------------------------------

def TanhTransition(x,y,omega_B=1,eps=1):
    return omega_B*np.tanh(y/eps)

def TanhTransitionwithGauss(x,y,omega_B=1,eps=1,A=1,sigma=1,dy=1):
    return omega_B*np.tanh((y+1*np.exp(-(x**2+(y-0.1)**2)/(2*0.05**2)))/eps)

def TanhTranistionwithExp(x,y,omega_B=1,eps=1,A=1,R=1):
    return omega_B*np.tanh((y+A*np.exp(-x*x/R))/eps)

def BetaPlaneTransition(x,y,omega_B):
    return omega_B*y

def EdgeTransitionFermi(x,y,omega_B=1,eps=1):
    return omega_B/(1+np.exp(-y/eps))

def EdgeTransitionOneSided(x,y,omega_B=1,eps=1):
    return omega_B*(y**2)/(y**2+eps**2)

#Interface Modes------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def KelvinModeInv(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1):
        
    alpha=omega_B*eps/S
    """ n=S/(2*n0)*2*pow(np.cosh(y/eps),-omega_B*eps/S)*np.cos(k*x)
    u=0.5*2*pow(np.cosh(y/eps),-omega_B*eps/S)*np.cos(k*x)
    v=0"""
    n=S/(2*n0)*A*pow(np.cosh(y/eps),-alpha)
    u=A/2*pow(np.cosh(y/eps),-alpha)
    v=0

    n=n*np.exp(-1j*k*x)
    u=u*np.exp(-1j*k*x)
    v=v*np.exp(-1j*k*x)

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]

    return sol

def KelvinModeInvLobe(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1,shift=0): #only works for one or less wavelengths in the domain!!!!

    """alpha=omega_B*eps/S
    z=x
    xmod=np.piecewise(z,[abs(z)<np.pi/(2*k),abs(z)>=np.pi/(2*k)],[lambda z: np.exp(-1j*k*z),lambda z: 0])
    n=S/(2*n0)*A*pow(np.cosh(y/eps),-alpha)*xmod
    u=A/2*pow(np.cosh(y/eps),-alpha)*xmod
    v=0"""

    alpha=omega_B*eps/S
    n=S/(2*n0)*A*pow(np.cosh(y/eps),-alpha)
    u=A/2*pow(np.cosh(y/eps),-alpha)
    v=0
    n=n*np.exp(-1j*k*(x-shift))
    u=u*np.exp(-1j*k*(x-shift))
    v=v*np.exp(-1j*k*(x-shift))

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    n=n*(1/2)*(1-np.tanh(((x-shift)-np.pi/(2*k))/0.1)*np.tanh(((x-shift)+np.pi/(2*k))/0.1))
    u=u*(1/2)*(1-np.tanh(((x-shift)-np.pi/(2*k))/0.1)*np.tanh(((x-shift)+np.pi/(2*k))/0.1))
    v=v*(1/2)*(1-np.tanh(((x-shift)-np.pi/(2*k))/0.1)*np.tanh(((x-shift)+np.pi/(2*k))/0.1))

    sol=[n,u,v]


    return sol

def KelvinModeInvSlab(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1):
    """
    n=S/(2*n0)*A*pow(np.cosh(y/eps),-omega_B*eps/S)*np.cos(k*x)
    u=A/2*pow(np.cosh(y/eps),-omega_B*eps/S)*np.cos(k*x)
    v=0
    """
    alpha=omega_B*eps/S
    n=S/(2*n0)*A*pow(np.cosh(y/eps),-alpha)
    u=A/2*pow(np.cosh(y/eps),-alpha)
    v=0

    n=n*(1/2)*(1-np.tanh((x-np.pi/(2*k))/0.1)*np.tanh((x+np.pi/(2*k))/0.1))
    u=u*(1/2)*(1-np.tanh((x-np.pi/(2*k))/0.1)*np.tanh((x+np.pi/(2*k))/0.1))
    v=v*(1/2)*(1-np.tanh((x-np.pi/(2*k))/0.1)*np.tanh((x+np.pi/(2*k))/0.1))

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]

    return sol

def KelvinModeVis(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1,odd=1):

    lamb_plus=(S*eps+np.sqrt(S**2+4*odd*(odd*k**2-omega_B)+0j))/(2*odd)
    lamb_minus=(S*eps-np.sqrt(S**2+4*odd*(odd*k**2-omega_B)+0j))/(2*odd)
    z=(1/np.cosh(y/eps))**2

    q_plus=A*((z)**(lamb_plus*eps/2))*hyp.Hypergeometric2F1(a=(eps*lamb_plus)/2,b=(eps*lamb_plus+1)/2,c=(eps*S)/(2*odd)+1/2,z=1-z,n=8)
    q_minus=A*((z)**(lamb_minus*eps/2))*hyp.Hypergeometric2F1(a=(eps*lamb_minus)/2,b=(eps*lamb_minus+1)/2,c=(eps*S)/(2*odd)+1/2,z=1-z,n=8)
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

def KelvinModeVisLobe(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1,odd=1,shift=0):

    lamb_plus=(S*eps+np.sqrt(S**2+4*odd*(odd*k**2-omega_B)+0j))/(2*odd)
    lamb_minus=(S*eps-np.sqrt(S**2+4*odd*(odd*k**2-omega_B)+0j))/(2*odd)
    z=(1/np.cosh(y/eps))**2

    q_plus=A*((z)**(lamb_plus*eps/2))*hyp.Hypergeometric2F1(a=(eps*lamb_plus)/2,b=(eps*lamb_plus+1)/2,c=(eps*S)/(2*odd)+1/2,z=1-z,n=8)
    q_minus=A*((z)**(lamb_minus*eps/2))*hyp.Hypergeometric2F1(a=(eps*lamb_minus)/2,b=(eps*lamb_minus+1)/2,c=(eps*S)/(2*odd)+1/2,z=1-z,n=8)
    u=0.5*(q_plus+q_minus)
    n=n0/S*u
    v=0

    n=n*np.exp(-1j*k*(x-shift))
    u=u*np.exp(-1j*k*(x-shift))
    v=v*np.exp(-1j*k*(x-shift))

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    n=n*(1/2)*(1-np.tanh(((x-shift)-np.pi/(2*k))/0.1)*np.tanh(((x-shift)+np.pi/(2*k))/0.1))
    u=u*(1/2)*(1-np.tanh(((x-shift)-np.pi/(2*k))/0.1)*np.tanh(((x-shift)+np.pi/(2*k))/0.1))
    v=v*(1/2)*(1-np.tanh(((x-shift)-np.pi/(2*k))/0.1)*np.tanh(((x-shift)+np.pi/(2*k))/0.1))

    sol=[n,u,v]

    return sol

def KelvinModeVisMinus(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1,odd=1):

    lamb=(-S-np.sqrt(S**2+4*k**2*odd**2-4*odd*omega_B+0j))/(2*odd)
        
    u=A*np.exp(1j*k*x)*(1j*1/np.cosh(y/eps))**(-lamb*eps+0j)*hyp.Hypergeometric2F1(a=(eps*lamb)/2,b=(eps*lamb+1)/2,c=(eps*S)/(2*odd)+0.5,z=1-(1/np.cosh(y/eps))**2,n=10)
    u=np.real(u)
    n=n0/S*u
    v=0

    sol=[n,u,v]

    return sol

def KelvinModeVisPlus(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1,odd=1):
        
    lamb=(-S+np.sqrt(S**2+4*k**2*odd**2-4*odd*omega_B+0j))/(2*odd)
        
    u=A*np.exp(1j*k*x)*(1j/np.cosh(y/eps))**(-lamb*eps+0j)*hyp.Hypergeometric2F1(a=(eps*lamb)/2,b=(eps*lamb+1)/2,c=(eps*S)/(2*odd)+0.5,z=1-(1/np.cosh(y/eps))**2,n=10)
    u=np.real(u)
    n=n0/S*u
    v=0

    sol=[n,u,v]

    return sol

def UpperYanaiMode(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1):
    """
    n=A*S/(2*n0)*(4*omega_B)/(-S*k+S*np.sqrt(k**2+4*omega_B/(S*eps)))*pow(np.cosh(y/eps),-omega_B*eps/S)*np.tanh(y/eps)*np.sin(-k*x)
    u=A*(8*omega_B)/(-S*k+S*np.sqrt(k**2+4*omega_B/(S*eps)))*pow(np.cosh(y/eps),-omega_B*eps/S)*np.tanh(y/eps)*np.sin(-k*x)
    v=A*pow(np.cosh(y/eps),-omega_B*eps/S)*np.cos(-k*x)
"""
    """alpha=omega_B*eps/S
    n=1j*A*S/(2*n0)*(4*omega_B)/(-S*k+S*np.sqrt(k**2+4*omega_B/(S*eps)))*pow(np.cosh(y/eps),-omega_B*eps/S)*np.tanh(y/eps)
    u=1j*A*(8*omega_B)/(-S*k+S*np.sqrt(k**2+4*omega_B/(S*eps)))*pow(np.cosh(y/eps),-omega_B*eps/S)*np.tanh(y/eps)
    v=A*pow(np.cosh(y/eps),-omega_B*eps/S)"""

    alpha=omega_B*eps/S
    omegas=ld.disprel_solver(alpha=alpha,m=0,k=k)
    w=np.max(omegas)
    q=1j*((2*A*omega_B)/(w-S*k))*pow(np.cosh(y/eps),-alpha)*np.tanh(y/eps)
    n=(q/2)*(n0/S)
    u=q/2
    v=A*pow(np.cosh(y/eps),-alpha)
    #print("test")

    n=n*np.exp(1j*k*x)
    u=u*np.exp(1j*k*x)
    v=v*np.exp(1j*k*x)

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]

    return sol

def UpperYanaiModeLobe(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1,shift=0):

    alpha=omega_B*eps/S
    omegas=ld.disprel_solver(alpha=alpha,m=0,k=k)
    w=np.max(omegas)
    q=1j*((2*A*omega_B)/(w-S*k))*pow(np.cosh(y/eps),-alpha)*np.tanh(y/eps)
    n=(q/2)*(n0/S)
    u=q/2
    v=A*pow(np.cosh(y/eps),-alpha)

    n=n*np.exp(1j*(k*(x-shift)-np.pi/2))
    u=u*np.exp(1j*(k*(x-shift)-np.pi/2))
    v=v*np.exp(1j*(k*(x-shift)-np.pi/2))

    n=n*(1/2)*(1-np.tanh(((x-shift)-np.pi/(2*k))/0.001)*np.tanh(((x-shift)+np.pi/(2*k))/0.001))
    u=u*(1/2)*(1-np.tanh(((x-shift)-np.pi/(2*k))/0.001)*np.tanh(((x-shift)+np.pi/(2*k))/0.001))
    v=v*(1/2)*(1-np.tanh(((x-shift)-np.pi/(2*k))/0.001)*np.tanh(((x-shift)+np.pi/(2*k))/0.001))

    """n=n*np.exp(1j*(k*x))
    u=u*np.exp(1j*(k*x))
    v=v*np.exp(1j*(k*x))

    n=n*(1/2)*(1-np.tanh(((x-shift)-np.pi/(k))/0.001)*np.tanh(((x-shift)+np.pi/(k))/0.001))
    u=u*(1/2)*(1-np.tanh(((x-shift)-np.pi/(k))/0.001)*np.tanh(((x-shift)+np.pi/(k))/0.001))
    v=v*(1/2)*(1-np.tanh(((x-shift)-np.pi/(k))/0.001)*np.tanh(((x-shift)+np.pi/(k))/0.001))"""

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]

    return sol

def UpperYanaiModePulse(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1,shift=0):

    alpha=omega_B*eps/S
    omegas=ld.disprel_solver(alpha=alpha,m=0,k=k)
    w=np.max(omegas)
    q=1j*((2*A*omega_B)/(w-S*k))*pow(np.cosh(y/eps),-alpha)*np.tanh(y/eps)
    n=(q/2)*(n0/S)
    u=q/2
    v=A*pow(np.cosh(y/eps),-alpha)

    n=n*np.exp(1j*(k*(x-shift)))
    u=u*np.exp(1j*(k*(x-shift)))
    v=v*np.exp(1j*(k*(x-shift)))

    n=n*(1/2)*(1-np.tanh(((x-shift)-np.pi/(k))/0.001)*np.tanh(((x-shift)+np.pi/(k))/0.001))
    u=u*(1/2)*(1-np.tanh(((x-shift)-np.pi/(k))/0.001)*np.tanh(((x-shift)+np.pi/(k))/0.001))
    v=v*(1/2)*(1-np.tanh(((x-shift)-np.pi/(k))/0.001)*np.tanh(((x-shift)+np.pi/(k))/0.001))

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]

    return sol

def LowerYanaiMode(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1):
    """
    n=A*S/(2*n0)*(4*omega_B)/(-S*k-S*np.sqrt(k**2+4*omega_B/(S*eps)))*pow(np.cosh(y/eps),-omega_B*eps/S)*np.tanh(y/eps)*np.sin(-k*x)
    u=A*(8*omega_B)/(-S*k-S*np.sqrt(k**2+4*omega_B/(S*eps)))*pow(np.cosh(y/eps),-omega_B*eps/S)*np.tanh(y/eps)*np.sin(-k*x)
    v=A*pow(np.cosh(y/eps),-omega_B*eps/S)*np.cos(-k*x)
"""
    """alpha=omega_B*eps/S
    n=1j*A*S/(2*n0)*(4*omega_B)/(-S*k-S*np.sqrt(k**2+4*omega_B/(S*eps)))*pow(np.cosh(y/eps),-omega_B*eps/S)*np.tanh(y/eps)
    u=1j*A*(8*omega_B)/(-S*k-S*np.sqrt(k**2+4*omega_B/(S*eps)))*pow(np.cosh(y/eps),-omega_B*eps/S)*np.tanh(y/eps)
    v=A*pow(np.cosh(y/eps),-omega_B*eps/S)"""

    alpha=omega_B*eps/S
    omegas=ld.disprel_solver(alpha=alpha,m=0,k=k)
    w=np.min(omegas)
    q=1j*(2*A*omega_B)/(w-S*k)*pow(np.cosh(y/eps),-alpha)*np.tanh(y/eps)
    n=(q/2)*(n0/S)
    u=q/2
    v=A*pow(np.cosh(y/eps),-alpha)

    n=n*np.exp(1j*k*x)
    u=u*np.exp(1j*k*x)
    v=v*np.exp(1j*k*x)

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]

    return sol

def LowerYanaiModeLobe(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1,shift=0):

    alpha=omega_B*eps/S
    omegas=ld.disprel_solver(alpha=alpha,m=0,k=k)
    w=np.min(omegas)
    q=1j*(2*A*omega_B)/(w-S*k)*pow(np.cosh(y/eps),-alpha)*np.tanh(y/eps)
    n=(q/2)*(n0/S)
    u=q/2
    v=A*pow(np.cosh(y/eps),-alpha)

    n=n*np.exp(1j*(k*(x-shift)-np.pi/2))
    u=u*np.exp(1j*(k*(x-shift)-np.pi/2))
    v=v*np.exp(1j*(k*(x-shift)-np.pi/2))

    n=n*(1/2)*(1-np.tanh(((x-shift)-np.pi/(2*k))/0.001)*np.tanh(((x-shift)+np.pi/(2*k))/0.001))
    u=u*(1/2)*(1-np.tanh(((x-shift)-np.pi/(2*k))/0.001)*np.tanh(((x-shift)+np.pi/(2*k))/0.001))
    v=v*(1/2)*(1-np.tanh(((x-shift)-np.pi/(2*k))/0.001)*np.tanh(((x-shift)+np.pi/(2*k))/0.001))

    """n=n*np.exp(1j*(k*x))
    u=u*np.exp(1j*(k*x))
    v=v*np.exp(1j*(k*x))

    n=n*(1/2)*(1-np.tanh(((x-shift)-np.pi/(k))/0.001)*np.tanh(((x-shift)+np.pi/(k))/0.001))
    u=u*(1/2)*(1-np.tanh(((x-shift)-np.pi/(k))/0.001)*np.tanh(((x-shift)+np.pi/(k))/0.001))
    v=v*(1/2)*(1-np.tanh(((x-shift)-np.pi/(k))/0.001)*np.tanh(((x-shift)+np.pi/(k))/0.001))"""

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]

    return sol

def UpperYanaiModeVis(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1,odd=1):

    """lamb=(S-np.sqrt(S**2+4*k**2*odd**3-4*odd**2*omega_B+0j))/(2*odd**2)
    z=(1/np.cosh(y/eps))**2
    W=(2*omega_B)/(S*eps)-(2*odd)/(S*(eps**2)*(odd+S*eps))*((k**2)*eps*(odd+S*eps)+lamb*(odd+2*S*eps-odd*lamb*eps))
    w=((S*k)/2)+(S/2)*np.sqrt((k**2)+2*W+0j)
        
    v=A*((-1)*z)**(lamb*eps/2)*hyp.Hypergeometric2F1(a=(eps*lamb)/2,b=(eps*lamb+1)/2,c=(eps*S)/(2*odd)+0.5,z=1-z,n=3)

    q1=(S*lamb*(1+z)+(z-1)*(odd*k**2-omega_B-odd*lamb**2))*hyp.Hypergeometric2F1(a=(eps*lamb)/2,b=(eps*lamb+1)/2,c=(eps*S)/(2*odd)+0.5,z=1-z)
    q2=-2*S*lamb*z*hyp.Hypergeometric2F1(a=1+(eps*lamb)/2,b=(1+eps*lamb)/2,c=1/2+(S*eps)/(2*odd),z=1-z)
    q=1j/(w-S*k)*(((-1)*z)**(lamb*eps/2))/(np.sqrt(1-z))*(q1+q2)"""

    """q1=(eps*odd*k**2-S*eps*lamb+odd*lamb*(z+lamb*eps*(z-1))-eps*omega_B)*hyp.Hypergeometric2F1(a=(eps*lamb)/2,b=(eps*lamb+1)/2,c=(eps*S)/(2*odd)+0.5,z=1-z,n=3)
    q2=-(z*odd*lamb*(1+lamb*eps)/(S*eps+odd))*(-S*eps+odd*(3*z-2+2*eps*lamb*(z-1)))*hyp.Hypergeometric2F1(a=1+(eps*lamb)/2,b=(3+eps*lamb)/2,c=3/2+(S*eps)/(2*odd),z=1-z,n=3)
    q3=-((1-z)*z**2)*((odd**2*lamb*(1+lamb*eps)*(2+lamb*eps)*(2+lamb*eps))/((S*eps+3*odd)*(S*eps+odd)))*hyp.Hypergeometric2F1(a=2+(eps*lamb)/2,b=(5+eps*lamb)/2,c=5/2+(S*eps)/(2*odd),z=1-z,n=3)
    q=(1j*np.sqrt(1-z)*(-z)**(lamb*eps/2))/(eps*(S*k-w))*(q1+q2+q3)

    q1=(S*eps+(S*eps+2*odd+2*eps*odd*lamb)*(np.cosh(y/eps))**2)*hyp.Hypergeometric2F1(a=1+(eps*lamb)/2,b=(eps*lamb+3)/2,c=(eps*S)/(2*odd)+1.5,z=1-z,n=3)
    q2=-2*odd*(2+lamb*eps)*hyp.Hypergeometric2F1(a=2+(eps*lamb)/2,b=(3+eps*lamb)/2,c=3/2+(S*eps)/(2*odd),z=1-z,n=3)
    q3=(-eps*(-k**2*odd+lamb*(S+odd*lamb)+omega_B)+odd*lamb*(1+eps*lamb)*z)*hyp.Hypergeometric2F1(a=(eps*lamb)/2,b=(1+eps*lamb)/2,c=1/2+(S*eps)/(2*odd),z=1-z,n=3)
    q=((-1j*np.tanh(y/eps)*(-z)**(lamb*eps/2))/(eps*(w-S*k)))*(((odd*lamb*(1+lamb*eps)*z**2)/(2*(S*eps+odd)))*(q1+q2)+q3)"""

    lamb_plus=(S+np.sqrt(S**2-4*odd*(omega_B-odd*k**2)+0j))/(2*odd)
    lamb_minus=(S-np.sqrt(S**2-4*odd*(omega_B-odd*k**2)+0j))/(2*odd)
    z=(1/np.cosh(y/eps))**2
    omega=(S*k/2)+(S/2)*np.sqrt(k**2+4*((omega_B-odd*k**2)/(S*eps+odd))+0j)

    a_plus=A*(z**(lamb_plus*eps/2))*hyp.Hypergeometric2F1(a=(eps*lamb_plus)/2,b=(eps*lamb_plus+1)/2,c=(eps*S)/(2*odd)+1/2,z=np.tanh(y/eps)**2,n=10)
    a_minus=A*(z**(lamb_minus*eps/2))*hyp.Hypergeometric2F1(a=(eps*lamb_minus)/2,b=(eps*lamb_minus+1)/2,c=(eps*S)/(2*odd)+1/2,z=np.tanh(y/eps)**2,n=10)
    v=(a_plus+a_minus)

    f0_plus=hyp.Hypergeometric2F1(a=(eps*lamb_plus)/2,b=(eps*lamb_plus+1)/2,c=(eps*S)/(2*odd)+1/2,z=np.tanh(y/eps)**2,n=10)
    f1_plus=hyp.Hypergeometric2F1(a=(eps*lamb_plus)/2+1,b=(eps*lamb_plus+1)/2+1,c=(eps*S)/(2*odd)+1/2+1,z=np.tanh(y/eps)**2,n=10)
    f2_plus=hyp.Hypergeometric2F1(a=(eps*lamb_plus)/2+2,b=(eps*lamb_plus+1)/2+2,c=(eps*S)/(2*odd)+1/2+2,z=np.tanh(y/eps)**2,n=10)
    q0_plus=(eps*(odd*k**2-omega_B-S*lamb_plus)+odd*lamb_plus*(z+eps*lamb_plus*(-np.tanh(y/eps)**2)))*f0_plus
    q1_plus=-((z*odd*lamb_plus*(1+lamb_plus*eps))/(S*eps+odd))*(-S*eps+odd*(-2+3*z+2*eps*lamb_plus*(-np.tanh(y/eps)**2)))*f1_plus
    q2_plus=-((np.tanh(y/eps)**2)*(z**2)*(odd**3)*lamb_plus*(1+lamb_plus*eps)*(2+lamb_plus*eps)*(3+lamb_plus*eps)/((S*eps+3*odd)*(S*eps+odd)))*f2_plus
    q_plus=((-1j*np.tanh(y/eps)*z**(lamb_plus*eps/2))/(eps*(omega-S*k)))*(q0_plus+q1_plus+q2_plus)

    f0_minus=hyp.Hypergeometric2F1(a=(eps*lamb_minus)/2,b=(eps*lamb_minus+1)/2,c=(eps*S)/(2*odd)+1/2,z=np.tanh(y/eps)**2,n=10)
    f1_minus=hyp.Hypergeometric2F1(a=(eps*lamb_minus)/2+1,b=(eps*lamb_minus+1)/2+1,c=(eps*S)/(2*odd)+1/2+1,z=np.tanh(y/eps)**2,n=10)
    f2_minus=hyp.Hypergeometric2F1(a=(eps*lamb_minus)/2+2,b=(eps*lamb_minus+1)/2+2,c=(eps*S)/(2*odd)+1/2+2,z=np.tanh(y/eps)**2,n=10)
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

def LowerYanaiModeVis(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1,odd=1):

    """lamb=(S-np.sqrt(S**2+4*k**2*odd**3-4*odd**2*omega_B+0j))/(2*odd**2)
    z=(1/np.cosh(y/eps))**2
    W=(2*omega_B)/(S*eps)-(2*odd)/(S*(eps**2)*(odd+S*eps))*((k**2)*eps*(odd+S*eps)+lamb*(odd+2*S*eps-odd*lamb*eps))
    w=((S*k)/2)-(S/2)*np.sqrt((k**2)+2*W+0j)
        
    v=A*((-1)*z)**(lamb*eps/2)*hyp.Hypergeometric2F1(a=(eps*lamb)/2,b=(eps*lamb+1)/2,c=(eps*S)/(2*odd)+0.5,z=1-z,n=3)"""

    """q1=(S*lamb*(1+z)+(z-1)*(odd*k**2-omega_B-odd*lamb**2))*hyp.Hypergeometric2F1(a=(eps*lamb)/2,b=(eps*lamb+1)/2,c=(eps*S)/(2*odd)+0.5,z=1-z)
    q2=-2*S*lamb*z*hyp.Hypergeometric2F1(a=1+(eps*lamb)/2,b=(1+eps*lamb)/2,c=1/2+(S*eps)/(2*odd),z=1-z)
    q=1j/(w-S*k)*(((-1)*z)**(lamb*eps/2))/(np.sqrt(1-z))*(q1+q2)"""

    """q1=(eps*odd*k**2-S*eps*lamb+odd*lamb*(z+lamb*eps*(z-1))-eps*omega_B)*hyp.Hypergeometric2F1(a=(eps*lamb)/2,b=(eps*lamb+1)/2,c=(eps*S)/(2*odd)+0.5,z=1-z,n=3)
    q2=-(z*odd*lamb*(1+lamb*eps)/(S*eps+odd))*(-S*eps+odd*(3*z-2+2*eps*lamb*(z-1)))*hyp.Hypergeometric2F1(a=1+(eps*lamb)/2,b=(3+eps*lamb)/2,c=3/2+(S*eps)/(2*odd),z=1-z,n=3)
    q3=-((1-z)*z**2)*((odd**2*lamb*(1+lamb*eps)*(2+lamb*eps)*(2+lamb*eps))/((S*eps+3*odd)*(S*eps+odd)))*hyp.Hypergeometric2F1(a=2+(eps*lamb)/2,b=(5+eps*lamb)/2,c=5/2+(S*eps)/(2*odd),z=1-z,n=3)
    q=(1j*np.sqrt(1-z)*(-z)**(lamb*eps/2))/(eps*(S*k-w))*(q1+q2+q3)"""

    """q1=(S*eps+(S*eps+2*odd+2*eps*odd*lamb)*(np.cosh(y/eps))**2)*hyp.Hypergeometric2F1(a=1+(eps*lamb)/2,b=(eps*lamb+3)/2,c=(eps*S)/(2*odd)+1.5,z=1-z,n=3)
    q2=-2*odd*(2+lamb*eps)*hyp.Hypergeometric2F1(a=2+(eps*lamb)/2,b=(3+eps*lamb)/2,c=3/2+(S*eps)/(2*odd),z=1-z,n=3)
    q3=(-eps*(-k**2*odd+lamb*(S+odd*lamb)+omega_B)+odd*lamb*(1+eps*lamb)*z)*hyp.Hypergeometric2F1(a=(eps*lamb)/2,b=(1+eps*lamb)/2,c=1/2+(S*eps)/(2*odd),z=1-z,n=3)
    q=((-1j*np.tanh(y/eps)*(-z)**(lamb*eps/2))/(eps*(w-S*k)))*(((odd*lamb*(1+lamb*eps)*z**2)/(2*(S*eps+odd)))*(q1+q2)+q3)

    u=A*q
    n=n0/S*u"""

    lamb_plus=(S+np.sqrt(S**2-4*odd*(omega_B-odd*k**2)+0j))/(2*odd)
    lamb_minus=(S-np.sqrt(S**2-4*odd*(omega_B-odd*k**2)+0j))/(2*odd)
    z=(1/np.cosh(y/eps))**2
    omega=(S*k/2)-(S/2)*np.sqrt(k**2+4*((omega_B-odd*k**2)/(S*eps+odd))+0j)

    a_plus=A*(z**(lamb_plus*eps/2))*hyp.Hypergeometric2F1(a=(eps*lamb_plus)/2,b=(eps*lamb_plus+1)/2,c=(eps*S)/(2*odd)+1/2,z=np.tanh(y/eps)**2,n=10)
    a_minus=A*(z**(lamb_minus*eps/2))*hyp.Hypergeometric2F1(a=(eps*lamb_minus)/2,b=(eps*lamb_minus+1)/2,c=(eps*S)/(2*odd)+1/2,z=np.tanh(y/eps)**2,n=10)
    v=(a_plus+a_minus)

    f0_plus=hyp.Hypergeometric2F1(a=(eps*lamb_plus)/2,b=(eps*lamb_plus+1)/2,c=(eps*S)/(2*odd)+1/2,z=np.tanh(y/eps)**2,n=10)
    f1_plus=hyp.Hypergeometric2F1(a=(eps*lamb_plus)/2+1,b=(eps*lamb_plus+1)/2+1,c=(eps*S)/(2*odd)+1/2+1,z=np.tanh(y/eps)**2,n=10)
    f2_plus=hyp.Hypergeometric2F1(a=(eps*lamb_plus)/2+2,b=(eps*lamb_plus+1)/2+2,c=(eps*S)/(2*odd)+1/2+2,z=np.tanh(y/eps)**2,n=10)
    q0_plus=(eps*(odd*k**2-omega_B-S*lamb_plus)+odd*lamb_plus*(z+eps*lamb_plus*(-np.tanh(y/eps)**2)))*f0_plus
    q1_plus=-((z*odd*lamb_plus*(1+lamb_plus*eps))/(S*eps+odd))*(-S*eps+odd*(-2+3*z+2*eps*lamb_plus*(-np.tanh(y/eps)**2)))*f1_plus
    q2_plus=-((np.tanh(y/eps)**2)*(z**2)*(odd**3)*lamb_plus*(1+lamb_plus*eps)*(2+lamb_plus*eps)*(3+lamb_plus*eps)/((S*eps+3*odd)*(S*eps+odd)))*f2_plus
    q_plus=((-1j*np.tanh(y/eps)*z**(lamb_plus*eps/2))/(eps*(omega-S*k)))*(q0_plus+q1_plus+q2_plus)

    f0_minus=hyp.Hypergeometric2F1(a=(eps*lamb_minus)/2,b=(eps*lamb_minus+1)/2,c=(eps*S)/(2*odd)+1/2,z=np.tanh(y/eps)**2,n=10)
    f1_minus=hyp.Hypergeometric2F1(a=(eps*lamb_minus)/2+1,b=(eps*lamb_minus+1)/2+1,c=(eps*S)/(2*odd)+1/2+1,z=np.tanh(y/eps)**2,n=10)
    f2_minus=hyp.Hypergeometric2F1(a=(eps*lamb_minus)/2+2,b=(eps*lamb_minus+1)/2+2,c=(eps*S)/(2*odd)+1/2+2,z=np.tanh(y/eps)**2,n=10)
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

def YanaiModeVisMinus(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1,odd=1):

    lamb=(-S-np.sqrt(S**2+4*k**2*odd**2-4*odd*omega_B+0j))/(2*odd)
    """w=(S*k/2)+(S/2)*np.sqrt(k**2*(2*omega_B/(S*eps)-(2*odd**2*(k**2*eps*(odd*S*eps)+lamb*(odd+2*S*eps-odd*lamb*eps)))/(S*eps**2*(odd+S*eps))))

    v=A*(1j*1/np.cosh(y/eps))**(-lamb*eps+0j)*hyp.Hypergeometric2F1((eps*lamb)/2,(eps*lamb+1)/2,(eps*S)/(2*odd)+0.5,1-(1/np.cosh(y/eps))**2)
    
    #devv=lamb*1/np.sinh(2*y/eps)*((-3*np.cosh(2*y/eps))*hyp.Hypergeometric2F1((eps*lamb)/2,(eps*lamb+1)/2,(eps*S)/(2*odd)+0.5,np.tanh(y/eps)**2)+2*hyp.Hypergeometric2F1(1+(eps*lamb)/2,(eps*lamb+1)/2,(eps*S)/(2*odd)+0.5,np.tanh(y/eps)**2))*(1j/np.cosh(y/eps))**(-eps*lamb)
    devv=A/(S*eps+odd)*lamb*(1j/np.cosh(y/eps))**(-eps*lamb)*((S*eps+odd)*hyp.Hypergeometric2F1((eps*lamb)/2,(eps*lamb+1)/2,(eps*S)/(2*odd)+0.5,(np.tanh(y/eps))**2)+odd*(1+eps*lamb)*hyp.Hypergeometric2F1(1+eps*lamb/2,0.5*(3+eps*lamb),0.5*(3+S*eps/odd),(np.tanh(y/eps))**2)/(np.cosh(y/eps))**2)*np.tanh(y/eps)
    dev2v=A/(eps*(S*eps+odd)*(S*eps+3*odd))*lamb*(1j/np.cosh(y/eps))**(-eps*lamb)*(0.5*(S**2*eps**2+4*S*eps*odd+3*odd**2)*(2-eps*lamb+eps*lamb*np.cosh(2*y/eps))*hyp.Hypergeometric2F1((eps*lamb)/2,(eps*lamb+1)/2,(eps*S)/(2*odd)+0.5,np.tanh(y/eps)**2)+odd*(1+eps*lamb)/(np.cosh(y/eps))**4*((S*eps+3*odd)*(2-eps*lamb+(-1*eps*lamb)*np.cosh(2*y/eps))*hyp.Hypergeometric2F1(1+eps*lamb/2,0.5*(3+eps*lamb),0.5*(3+S*eps/odd),(np.tanh(y/eps))**2)+odd*(6+5*eps*lamb+eps**2+lamb**2)*hyp.Hypergeometric2F1(2+eps*lamb/2,0.5*(5+eps*lamb),0.5*(5+S*eps/odd),(np.tanh(y/eps))**2)*(np.tanh(y/eps))**2))
    
    u=0.5*(-1j*S)/(w-S*k)*np.exp(-1j*k*x)*(S*devv-omega_B*np.tanh(y/eps)*v+odd*k**2*np.tanh(y/eps)*v-odd*np.tanh(y/eps)*dev2v)
    v=np.real(np.exp(-1j*k*x)*v)
    u=np.real(u)
    n=n0/S*u"""

    W=(2*omega_B)/(S*eps)-(2*odd)/(S*(eps**2)*(odd+S*eps))*((k**2)*eps*(odd+S*eps)+lamb*(odd+2*S*eps-odd*lamb*eps))
    w=((S*k)/2)+(S/2)*np.sqrt((k**2)+2*W)
    z=(1/np.cosh(y/eps))**2

    """v=A*((-z)**(lamb*eps/2))*hyp.Hypergeometric2F1(a=eps*lamb/2,b=(eps*lamb+1)/2,c=(S*eps+odd)/(2*odd),z=1-z)
    dev1_1=((lamb*(1+eps*lamb))/(1+S*eps/odd))*hyp.Hypergeometric2F1(a=1+eps*lamb/2,b=1+(1+eps*lamb)/2,c=1.5+S*eps/(2*odd),z=1-z)*z*((-z)**(eps*lamb/2))*np.tanh(y/eps)
    dev1_2=lamb*hyp.Hypergeometric2F1(a=eps*lamb/2,b=(1+eps*lamb)/2,c=0.5+(S*eps/(2*odd)),z=1-z)*z*((-z)**(-1+eps*lamb/2))*np.tanh(y/eps)
    dev1=dev1_1+dev1_2
    dev2_1=((lamb*(1+eps*lamb))/(eps*(1+S*eps/odd)))*hyp.Hypergeometric2F1(1+eps*lamb/2,b=1+(1+eps*lamb)/2,c=1.5+(S*eps)/(2*odd),z=1-z)*(z**2)*(-z)**(eps*lamb/2)
    dev2_2=(lamb/eps)*hyp.Hypergeometric2F1(a=eps*lamb/2,b=(1+eps*lamb)/2,c=0.5+(S*eps)/(2*odd),z=1-z)*(z**2)*(-z)**(-1+eps*lamb/2)
    dev2_3=-2*((lamb*(1+eps*lamb))/(1+S*eps/odd))*hyp.Hypergeometric2F1(a=1+eps*lamb/2,b=1+(1+eps*lamb)/2,c=1.5+(S*eps)/(2*odd),z=1-z)*z*((-z)**(+eps*lamb/2))*(np.tanh(y/eps))**2
    dev2_4=((lamb*(1+eps*lamb/2)*(1+eps*lamb)*(1+(1+eps*lamb/2)))/(eps*(0.5+S*eps/(2*odd))*(1.5+S*eps/(2*odd))))*hyp.Hypergeometric2F1(a=2+eps*lamb/2,b=2+(1+eps*lamb)/2,c=2.5+S*eps/(2*odd),z=1-z)*(z**2)*((-z)**(eps*lamb/2))*(np.tanh(y/eps))**2
    dev2_5=2*(lamb/eps)*(-1+eps*lamb/2)*hyp.Hypergeometric2F1(a=eps*lamb/2,b=(1+eps*lamb)/2,c=0.5+S*eps/(2*odd),z=1-z)*(z**2)*((-z)**(-2+eps*lamb/2))*(np.tanh(y/eps))**2
    dev2_6=-2*(lamb/eps)*hyp.Hypergeometric2F1(a=eps*lamb/2,b=(1+eps*lamb)/2,c=0.5+S*eps/(2*odd),z=1-z)*z*((-z)**(-1+eps*lamb/2))*(np.tanh(y/eps))**2
    dev2_7=2*(lamb**2)*((1+eps*lamb)/(1+S*eps/odd))*hyp.Hypergeometric2F1(a=1+eps*lamb/2,b=1+(1+eps*lamb)/2,c=1.5+S*eps/(2*odd),z=1-z)*(z**2)*((-z)**(-1+eps*lamb/2))*(np.tanh(y/eps))**2
    dev2=dev2_1+dev2_2+dev2_3+dev2_4+dev2_5+dev2_6+dev2_7"""

    v=A*((-z)**(-lamb*eps/2))*hyp.Hypergeometric2F1(a=eps*lamb/2,b=(eps*lamb+1)/2,c=(S*eps+odd)/(2*odd),z=1-z)
    dev1_1=((lamb*(1+eps*lamb))/(1+S*eps/odd))*hyp.Hypergeometric2F1(a=1+eps*lamb/2,b=1+(1+eps*lamb)/2,c=1.5+S*eps/(2*odd),z=1-z)*z*((-z)**(-eps*lamb/2))*np.tanh(y/eps)
    dev1_2=-lamb*hyp.Hypergeometric2F1(a=eps*lamb/2,b=(1+eps*lamb)/2,c=0.5+(S*eps/(2*odd)),z=1-z)*z*((-z)**(-1-eps*lamb/2))*np.tanh(y/eps)
    dev1=dev1_1+dev1_2
    dev2_1=((lamb*(1+eps*lamb))/(eps*(1+S*eps/odd)))*hyp.Hypergeometric2F1(1+eps*lamb/2,b=1+(1+eps*lamb)/2,c=1.5+(S*eps)/(2*odd),z=1-z)*(z**2)*(-z)**(-eps*lamb/2)
    dev2_2=-(lamb/eps)*hyp.Hypergeometric2F1(a=eps*lamb/2,b=(1+eps*lamb)/2,c=0.5+(S*eps)/(2*odd),z=1-z)*(z**2)*(-z)**(-1-eps*lamb/2)
    dev2_3=-2*((lamb*(1+eps*lamb))/(1+S*eps/odd))*hyp.Hypergeometric2F1(a=1+eps*lamb/2,b=1+(1+eps*lamb)/2,c=1.5+(S*eps)/(2*odd),z=1-z)*z*((-z)**(-eps*lamb/2))*(np.tanh(y/eps))**2
    dev2_4=((lamb*(1+eps*lamb/2)*(1+eps*lamb)*(1+(1+eps*lamb/2)))/(eps*(0.5+S*eps/(2*odd))*(1.5+S*eps/(2*odd))))*hyp.Hypergeometric2F1(a=2+eps*lamb/2,b=2+(1+eps*lamb)/2,c=2.5+S*eps/(2*odd),z=1-z)*(z**2)*((-z)**(-eps*lamb/2))*(np.tanh(y/eps))**2
    dev2_5=2*(lamb/eps)*(1+eps*lamb/2)*hyp.Hypergeometric2F1(a=eps*lamb/2,b=(1+eps*lamb)/2,c=0.5+S*eps/(2*odd),z=1-z)*(z**2)*((-z)**(-2-eps*lamb/2))*(np.tanh(y/eps))**2
    dev2_6=+2*(lamb/eps)*hyp.Hypergeometric2F1(a=eps*lamb/2,b=(1+eps*lamb)/2,c=0.5+S*eps/(2*odd),z=1-z)*z*((-z)**(-1-eps*lamb/2))*(np.tanh(y/eps))**2
    dev2_7=-2*(lamb**2)*((1+eps*lamb)/(1+S*eps/odd))*hyp.Hypergeometric2F1(a=1+eps*lamb/2,b=1+(1+eps*lamb)/2,c=1.5+S*eps/(2*odd),z=1-z)*(z**2)*((-z)**(-1-eps*lamb/2))*(np.tanh(y/eps))**2
    dev2=dev2_1+dev2_2+dev2_3+dev2_4+dev2_5+dev2_6+dev2_7

    q=((-1j)/(w-S*k))*(S*dev1-np.tanh(y/eps)*(omega_B-odd*k**2)*v+odd*np.tanh(y/eps)*dev2)

    n=(q/2)*(n0/S)
    u=q/2
    u=u*np.exp(1j*k*x)
    u=u
    u=np.real(u)
    v=v*np.exp(1j*k*x)
    v=np.real(v)
    n=n0/S*u

    sol=[n,u,v]

    return sol

def YanaiModeVisPlus(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1,odd=1):

    lamb=(-S+np.sqrt(S**2+4*k**2*odd**2-4*odd*omega_B+0j))/(2*odd)
    w=S*k/2+S/2*np.sqrt(k**2*(2*omega_B/(S*eps)-(2*odd**2*(k**2*eps*(odd*S*eps)+lamb*(odd+2*S*eps-odd*lamb*eps)))/(S*eps**2*(odd+S*eps))))

    v=A*(1j*1/np.cosh(y/eps))**(-lamb*eps+0j)*hyp.Hypergeometric2F1((eps*lamb)/2,(eps*lamb+1)/2,(eps*S)/(2*odd)+0.5,1-(1/np.cosh(y/eps))**2)
    
    #devv=lamb*1/np.sinh(2*y/eps)*((-3*np.cosh(2*y/eps))*hyp.Hypergeometric2F1((eps*lamb)/2,(eps*lamb+1)/2,(eps*S)/(2*odd)+0.5,np.tanh(y/eps)**2)+2*hyp.Hypergeometric2F1(1+(eps*lamb)/2,(eps*lamb+1)/2,(eps*S)/(2*odd)+0.5,np.tanh(y/eps)**2))*(1j/np.cosh(y/eps))**(-eps*lamb)
    devv=A/(S*eps+odd)*lamb*(1j/np.cosh(y/eps))**(-eps*lamb)*((S*eps+odd)*hyp.Hypergeometric2F1((eps*lamb)/2,(eps*lamb+1)/2,(eps*S)/(2*odd)+0.5,(np.tanh(y/eps))**2)+odd*(1+eps*lamb)*hyp.Hypergeometric2F1(1+eps*lamb/2,0.5*(3+eps*lamb),0.5*(3+S*eps/odd),(np.tanh(y/eps))**2)/(np.cosh(y/eps))**2)*np.tanh(y/eps)
    dev2v=A/(eps*(S*eps+odd)*(S*eps+3*odd))*lamb*(1j/np.cosh(y/eps))**(-eps*lamb)*(0.5*(S**2*eps**2+4*S*eps*odd+3*odd**2)*(2-eps*lamb+eps*lamb*np.cosh(2*y/eps))*hyp.Hypergeometric2F1((eps*lamb)/2,(eps*lamb+1)/2,(eps*S)/(2*odd)+0.5,np.tanh(y/eps)**2)+odd*(1+eps*lamb)/(np.cosh(y/eps))**4*((S*eps+3*odd)*(2-eps*lamb+(-1*eps*lamb)*np.cosh(2*y/eps))*hyp.Hypergeometric2F1(1+eps*lamb/2,0.5*(3+eps*lamb),0.5*(3+S*eps/odd),(np.tanh(y/eps))**2)+odd*(6+5*eps*lamb+eps**2+lamb**2)*hyp.Hypergeometric2F1(2+eps*lamb/2,0.5*(5+eps*lamb),0.5*(5+S*eps/odd),(np.tanh(y/eps))**2)*(np.tanh(y/eps))**2))
    
    u=0.5*(-1j*S)/(w-S*k)*np.exp(-1j*k*x)*(S*devv-omega_B*np.tanh(y/eps)*v+odd*k**2*np.tanh(y/eps)*v-odd*np.tanh(y/eps)*dev2v)
    v=np.real(np.exp(-1j*k*x)*v)
    u=np.real(u)
    n=n0/S*u

    sol=[n,u,v]

    return sol


def RossbyMode(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1,m=1,l=1):

    alpha=omega_B*eps/S
    z=np.tanh(y/eps)
    mu=np.sqrt((l-m)**2)
    omegas=ld.disprel_solver(alpha=alpha,m=1,k=k)
    omegas=np.sort(omegas)
    w=omegas[1]
    print(w)
    derivLegendre=((np.cosh(y/eps)**(-2))/(eps*(z**2-1)))*(-1*(l+1)*z*leg.LegendreP(z,l,mu)+(l-mu+1)*leg.LegendreP(z,l+1,mu))

    q=(-1j*S*A/(w-S*k))*(derivLegendre-(omega_B*z/S)*leg.LegendreP(z,l,mu))
    r=(-1j*S*A/(w+S*k))*(derivLegendre+(omega_B*z/S)*leg.LegendreP(z,l,mu))
    u=(q-r)/2
    n=(n0/(2*S))*(q+r)
    v=A*leg.LegendreP(z,l,mu)

    n=n*np.exp(1j*k*x)
    u=u*np.exp(1j*k*x)
    v=v*np.exp(1j*k*x)

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)


    """v=A*leg.LegendreP(np.tanh(y/eps),l,mu)*np.exp(1j*(k*x))
    v=np.real(v)
    u=(S*A*-1j*np.exp(1j*k*x))/(w**2-S**2*k**2)*(np.tanh(y/eps)*leg.LegendreP(np.tanh(y/eps),l,mu)*((l+1)*k*S-omega_B*eps*w/S)-k*S*(l+1-mu)*leg.LegendreP(np.tanh(y/eps),l+1,mu))
    u=np.real(u)
    n=(1j*n0*A*np.exp(1j*k*x))/(w**2-S**2*k**2)*(k*eps*omega_B+(l+1)*np.tanh(y/eps)*w*leg.LegendreP(np.tanh(y/eps),l,mu)+(mu-l-1)*w*leg.LegendreP(np.tanh(y/eps),l+1,mu))
    n=np.real(n)"""

    sol=[n,u,v]

    return sol

def UpperPoincareMode(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1,m=1,l=1):

    alpha=omega_B*eps/S
    z=np.tanh(y/eps)
    mu=np.sqrt((l-m)**2)
    omegas=ld.disprel_solver(alpha=alpha,m=1,k=k)
    omegas=np.sort(omegas)
    w=omegas[2]
    print(w)
    derivLegendre=((np.cosh(y/eps)**(-2))/(eps*(z**2-1)))*(-1*(l+1)*z*leg.LegendreP(z,l,mu)+(l-mu+1)*leg.LegendreP(z,l+1,mu))

    q=(-1j*S*A/(w-S*k))*(derivLegendre-(omega_B*z/S)*leg.LegendreP(z,l,mu))
    r=(-1j*S*A/(w+S*k))*(derivLegendre+(omega_B*z/S)*leg.LegendreP(z,l,mu))
    u=(q-r)/2
    n=(n0/(2*S))*(q+r)
    v=A*leg.LegendreP(z,l,mu)

    n=n*np.exp(1j*k*x)
    u=u*np.exp(1j*k*x)
    v=v*np.exp(1j*k*x)

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)


    """v=A*leg.LegendreP(np.tanh(y/eps),l,mu)*np.exp(1j*(k*x))
    v=np.real(v)
    u=(S*A*-1j*np.exp(1j*k*x))/(w**2-S**2*k**2)*(np.tanh(y/eps)*leg.LegendreP(np.tanh(y/eps),l,mu)*((l+1)*k*S-omega_B*eps*w/S)-k*S*(l+1-mu)*leg.LegendreP(np.tanh(y/eps),l+1,mu))
    u=np.real(u)
    n=(1j*n0*A*np.exp(1j*k*x))/(w**2-S**2*k**2)*(k*eps*omega_B+(l+1)*np.tanh(y/eps)*w*leg.LegendreP(np.tanh(y/eps),l,mu)+(mu-l-1)*w*leg.LegendreP(np.tanh(y/eps),l+1,mu))
    n=np.real(n)"""

    sol=[n,u,v]

    return sol

def LowerPoincareMode(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1,m=1,l=1):

    alpha=omega_B*eps/S
    z=np.tanh(y/eps)
    mu=np.sqrt((l-m)**2)
    omegas=ld.disprel_solver(alpha=alpha,m=1,k=k)
    omegas=np.sort(omegas)
    w=omegas[0]
    print(w)
    derivLegendre=((np.cosh(y/eps)**(-2))/(eps*(z**2-1)))*(-1*(l+1)*z*leg.LegendreP(z,l,mu)+(l-mu+1)*leg.LegendreP(z,l+1,mu))

    q=(-1j*S*A/(w-S*k))*(derivLegendre-(omega_B*z/S)*leg.LegendreP(z,l,mu))
    r=(-1j*S*A/(w+S*k))*(derivLegendre+(omega_B*z/S)*leg.LegendreP(z,l,mu))
    u=(q-r)/2
    n=(n0/(2*S))*(q+r)
    v=A*leg.LegendreP(z,l,mu)

    n=n*np.exp(1j*k*x)
    u=u*np.exp(1j*k*x)
    v=v*np.exp(1j*k*x)

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)


    """v=A*leg.LegendreP(np.tanh(y/eps),l,mu)*np.exp(1j*(k*x))
    v=np.real(v)
    u=(S*A*-1j*np.exp(1j*k*x))/(w**2-S**2*k**2)*(np.tanh(y/eps)*leg.LegendreP(np.tanh(y/eps),l,mu)*((l+1)*k*S-omega_B*eps*w/S)-k*S*(l+1-mu)*leg.LegendreP(np.tanh(y/eps),l+1,mu))
    u=np.real(u)
    n=(1j*n0*A*np.exp(1j*k*x))/(w**2-S**2*k**2)*(k*eps*omega_B+(l+1)*np.tanh(y/eps)*w*leg.LegendreP(np.tanh(y/eps),l,mu)+(mu-l-1)*w*leg.LegendreP(np.tanh(y/eps),l+1,mu))
    n=np.real(n)"""

    sol=[n,u,v]

    return sol

def StandingGaussian(x,y,n0=1,sigma=1,x0=0,y0=0):

    n=n0*np.exp(-(((x-x0)**2)+((y-y0)**2))/(2*sigma**2))
    u=0
    v=0
    
    sol=[n,u,v]
    return sol

def AntiKelvinModeVis(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1,odd=1):

    """lamb=-(S*eps)/(2*odd)+(1/(2*odd))*np.sqrt(S**2+4*odd*(odd*k**2-omega_B))
    z=(1/np.cosh(y/eps))**2
        
    r=A*(z)**(lamb*eps/2)*hyp.Hypergeometric2F1(a=(eps*lamb)/2,b=(eps*lamb+1)/2,c=(eps*S)/(2*odd)+lamb*eps+1,z=z,n=3)"""

    z=(1/np.cosh(y/eps))**2

    kappa_plus=-S/(2*odd)+(1/(2*odd))*np.sqrt(S**2+4*odd*(odd*k**2-omega_B))
    kappa_minus=-S/(2*odd)-(1/(2*odd))*np.sqrt(S**2+4*odd*(odd*k**2-omega_B))

    A1=A*(z**(kappa_plus*eps/2))*hyp.Hypergeometric2F1(a=(eps*kappa_plus)/2,b=(eps*kappa_plus+1)/2,c=(eps*S)/(2*odd)+kappa_plus*eps+1,z=z,n=10)
    A2=A*(z**(-S*eps/(2*odd)-kappa_minus*eps/2))*hyp.Hypergeometric2F1(a=(-S*eps/(odd)-eps*kappa_minus)/2,b=(-S*eps/(odd)-eps*kappa_minus)/2+0.5,c=1-(eps*S)/(2*odd)-kappa_minus*eps,z=z,n=10)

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

def AntiKelvinModeVisLobe(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1,odd=1,shift=0):

    """lamb=-(S*eps)/(2*odd)+(1/(2*odd))*np.sqrt(S**2+4*odd*(odd*k**2-omega_B))
    z=(1/np.cosh(y/eps))**2
        
    r=A*(z)**(lamb*eps/2)*hyp.Hypergeometric2F1(a=(eps*lamb)/2,b=(eps*lamb+1)/2,c=(eps*S)/(2*odd)+lamb*eps+1,z=z,n=3)"""

    z=(1/np.cosh(y/eps))**2

    kappa_plus=-S/(2*odd)+(1/(2*odd))*np.sqrt(S**2+4*odd*(odd*k**2-omega_B))
    kappa_minus=-S/(2*odd)-(1/(2*odd))*np.sqrt(S**2+4*odd*(odd*k**2-omega_B))

    A1=A*(z**(kappa_plus*eps/2))*hyp.Hypergeometric2F1(a=(eps*kappa_plus)/2,b=(eps*kappa_plus+1)/2,c=(eps*S)/(2*odd)+kappa_plus*eps+1,z=z,n=10)
    A2=A*(z**(-S*eps/(2*odd)-kappa_minus*eps/2))*hyp.Hypergeometric2F1(a=(-S*eps/(odd)-eps*kappa_minus)/2,b=(-S*eps/(odd)-eps*kappa_minus)/2+0.5,c=1-(eps*S)/(2*odd)-kappa_minus*eps,z=z,n=10)

    r=A1+A2

    u=-r
    n=n0/S*r
    v=0

    n=n*np.exp(-1j*k*(x-shift))
    u=u*np.exp(-1j*k*(x-shift))
    v=v*np.exp(-1j*k*(x-shift))

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    n=n*(1/2)*(1-np.tanh(((x-shift)-np.pi/(2*k))/0.1)*np.tanh(((x-shift)+np.pi/(2*k))/0.1))
    u=u*(1/2)*(1-np.tanh(((x-shift)-np.pi/(2*k))/0.1)*np.tanh(((x-shift)+np.pi/(2*k))/0.1))
    v=v*(1/2)*(1-np.tanh(((x-shift)-np.pi/(2*k))/0.1)*np.tanh(((x-shift)+np.pi/(2*k))/0.1))

    sol=[n,u,v]

    return sol

def AntiYanaiModeVis(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1,odd=1):

    z=(1/np.cosh(y/eps))**2

    #kappa roots
    kappa_plus=-S/(2*odd)+(1/(2*odd))*np.sqrt(S**2+4*odd*(odd*k**2-omega_B))
    kappa_minus=-S/(2*odd)-(1/(2*odd))*np.sqrt(S**2+4*odd*(odd*k**2-omega_B))

    #dispersion relation
    omega=-S*k/2-(S/2)*np.sqrt(k**2-4*(omega_B-odd*k**2)/(S*eps-odd))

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


#Interpolation obtained mode profiles (k is always 1)------------------------------------------------------------------------------------------------------------------------------------------

def ReadModeProfileOriginal(path="../modeprofiles/ "):

    #Read the file
    with h5py.File(path,"r") as f:
        print("Opening mode reconstruction data from "+path)
        ndata=f["density"][:]
        udata=f["velocity in x"][:]
        vdata=f["velocity in y"][:]

    ndata=np.asarray(ndata)
    udata=np.asarray(udata)
    vdata=np.asarray(vdata)

    ndata=np.real(ndata)
    udata=np.real(udata)
    vdata=np.real(vdata)

    return [ndata,udata,vdata]


def ReadModeProfile(ymax,ny,path="../modeprofiles/ ",k=1):

    #Read the file
    with h5py.File(path,"r") as f:
        print("Opening mode reconstruction data from "+path)
        ndata=f["density"][:]
        udata=f["velocity in x"][:]
        vdata=f["velocity in y"][:]

    ndata=np.asarray(ndata)
    udata=np.asarray(udata)
    vdata=np.asarray(vdata)
    
    #Establish the correct sets of coordinates
    zs=np.linspace(-1,1,101)
    ys=[]
    for i in range(len(zs)):
        if zs[i]!=0:
            ys.append(np.arctanh(zs[i])*ymax)
        else:
            ys.append(0)
    ycoords=np.linspace(-ymax,ymax,ny)

    ndata=np.real(ndata)
    udata=np.real(udata)
    vdata=np.real(vdata)

    #Calculate the y=0 part, through interpolation
    interp_funcn = interp1d(ys, ndata, kind='slinear')
    nnew = interp_funcn(ycoords)
    interp_funcu = interp1d(ys, udata, kind='slinear')
    unew = interp_funcu(ycoords)
    interp_funcv = interp1d(ys, vdata, kind='slinear')
    vnew = interp_funcv(ycoords)

    return [nnew,unew,vnew]

def ReadReconstructedMode(xmax,ymax,nx,ny,path="../modeprofiles/ ",k=1,nphase=0,uphase=0,vphase=0):

    #Read the file
    with h5py.File(path,"r") as f:
        print("Opening mode reconstruction data from "+path)
        ndata=f["density"][:]
        udata=f["velocity in x"][:]
        vdata=f["velocity in y"][:]

    ndata=np.asarray(ndata)
    udata=np.asarray(udata)
    vdata=np.asarray(vdata)
    
    #Establish the correct sets of coordinates
    zs=np.linspace(-1,1,len(ndata))
    ys=[]
    for i in range(len(zs)):
        if zs[i]!=0:
            ys.append(np.arctanh(zs[i]))
        else:
            ys.append(0)
    xcoords=np.linspace(-xmax,xmax,nx)#points for the grid to be used
    ycoords=np.linspace(-ymax,ymax,ny)

    n=[]
    u=[]
    v=[]

    #Calculate the y=0 part, through interpolation
    interp_funcn = interp1d(ys, ndata, kind='linear')
    nnew = interp_funcn(ycoords)
    interp_funcu = interp1d(ys, udata, kind='linear')
    unew = interp_funcu(ycoords)
    interp_funcv = interp1d(ys, vdata, kind='linear')
    vnew = interp_funcv(ycoords)

    #Calculate the whole grid
    for i in range(len(xcoords)):
        n.append(nnew*np.exp(1j*k*xcoords[i]+1j*nphase))
        u.append(unew*np.exp(1j*k*xcoords[i]+1j*uphase))
        v.append(vnew*np.exp(1j*k*xcoords[i]+1j*vphase))

    #Method to transpose the matrices
    def transpose_matrix(matrix):
        # Use list comprehension to transpose the matrix
        transposed = [[matrix[row][col] for row in range(len(matrix))] for col in range(len(matrix[0]))]
        
        return transposed

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]
    return sol

#Edge Modes--------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def KelvinEdgeMode(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1):
    alpha=omega_B*eps/S
    n=S/(2*n0)*A*(S*(1+np.exp(y/eps)))**(-alpha)
    u=A/2*(S*(1+np.exp(y/eps)))**(-alpha)
    v=0

    n=n*np.exp(-1j*k*x)
    u=u*np.exp(-1j*k*x)
    v=v*np.exp(-1j*k*x)

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]

    return sol

def KelvinOneSidedEdgeMode(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1):
    alpha=omega_B*eps/S
    #print(y)
    z=y[0]
    q=np.piecewise(z,[z>0,z<=0],[lambda z: A*np.exp(-omega_B*z/S)*np.exp(omega_B*eps/S*np.arctan(z/eps)),lambda z: A*np.exp(omega_B*z/S)*np.exp(omega_B*eps/S*np.arctan(-z/eps))])
    n=q
    u=n
    n=n/2*n0/S
    u=u/2
    v=0

    n=n*np.exp(-1j*k*x)
    u=u*np.exp(-1j*k*x)
    v=v*np.exp(-1j*k*x)
    n=np.real(n)
    u=np.real(u)
    v=np.real(v)
    sol=[n,u,v]

    return sol

def ReadReconstructedModeEdge(xmax,ymax,nx,ny,path="../modeprofiles/ ",k=1,nphase=0,uphase=0,vphase=0):

    #Read the file
    with h5py.File(path,"r") as f:
        print("Opening mode reconstruction data from "+path)
        ndata=f["density"][:]
        udata=f["velocity in x"][:]
        vdata=f["velocity in y"][:]

    ndata=np.asarray(ndata)
    udata=np.asarray(udata)
    vdata=np.asarray(vdata)
    
    #Establish the correct sets of coordinates
    zs=np.linspace(0,1,len(ndata))
    ys=[]
    for i in range(len(zs)):
        if zs[i]!=0:
            ys.append(np.log((zs[i])/(1-zs[i])))
        else:
            ys.append(0)
    xcoords=np.linspace(-xmax,xmax,nx)#points for the grid to be used
    ycoords=np.linspace(-ymax,ymax,ny)

    n=[]
    u=[]
    v=[]

    #Calculate the y=0 part, through interpolation
    interp_funcn = interp1d(ys, ndata, kind='linear')
    nnew = interp_funcn(ycoords)
    interp_funcu = interp1d(ys, udata, kind='linear')
    unew = interp_funcu(ycoords)
    interp_funcv = interp1d(ys, vdata, kind='linear')
    vnew = interp_funcv(ycoords)

    #Calculate the whole grid
    for i in range(len(xcoords)):
        n.append(nnew*np.exp(1j*k*xcoords[i]+1j*nphase))
        u.append(unew*np.exp(1j*k*xcoords[i]+1j*uphase))
        v.append(vnew*np.exp(1j*k*xcoords[i]+1j*vphase))

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]
    return sol

def ReadReconstructedModeEdgeOnesided(xmax,ymax,nx,ny,path="../modeprofiles/ ",k=1,nphase=0,uphase=0,vphase=0):

    #Read the file
    with h5py.File(path,"r") as f:
        print("Opening mode reconstruction data from "+path)
        ndata=f["density"][:]
        udata=f["velocity in x"][:]
        vdata=f["velocity in y"][:]

    ndata=np.asarray(ndata)
    udata=np.asarray(udata)
    vdata=np.asarray(vdata)
    
    #Establish the correct sets of coordinates
    zs=np.linspace(0,1,len(ndata))
    ys=[]
    for i in range(len(zs)):
        if zs[i]!=0:
            ys.append(np.sqrt((zs[i])/(1-zs[i])))
        else:
            ys.append(0)
    xcoords=np.linspace(-xmax,xmax,nx)#points for the grid to be used
    ycoords=np.linspace(0,ymax,ny)

    n=[]
    u=[]
    v=[]

    #Calculate the y=0 part, through interpolation
    interp_funcn = interp1d(ys, ndata, kind='linear')
    nnew = interp_funcn(ycoords)
    interp_funcu = interp1d(ys, udata, kind='linear')
    unew = interp_funcu(ycoords)
    interp_funcv = interp1d(ys, vdata, kind='linear')
    vnew = interp_funcv(ycoords)

    #Calculate the whole grid
    for i in range(len(xcoords)):
        n.append(nnew*np.exp(1j*k*xcoords[i]+1j*nphase))
        u.append(unew*np.exp(1j*k*xcoords[i]+1j*uphase))
        v.append(vnew*np.exp(1j*k*xcoords[i]+1j*vphase))

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]
    return sol

def EdgeUpperPoincareMode(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,k=1,m=1):

    omegas=ld.edge_disprel_solver(alpha=omega_B,S=S,eps=eps,m=1,k=k)
    w=np.max(omegas)

    c2=(omega_B**2)/(4*S**2*eps**2)-k*omega_B/(16*w*eps**3)
    c1=(omega_B**2)/(4*S**2*eps)
    c0=k**2-(w**2)/S**2+k*omega_B/(4*w*eps)+(omega_B**2)/(4*S**2)
    z=y+c1/(2*c2)

    hm=scipy.special.hermite(c2*z,m) #hermite of order m
    hm_1=scipy.special.hermite(c2*z,m-1) #hermite of order m-1

    v=A*np.exp(-(c2**2)*(z**2)/2)*hm(c2*z)
    q=-1j*A*np.exp*(-(z**2)*(c2**2)/2)/(w-S*k)*(2*S*m*c2*hm_1(c2*z)-(omega_B/(1+np.exp(-y/eps))+S*c2**2*z)*hm(c2*z))
    r=-1j*A*np.exp*(-(z**2)*(c2**2)/2)/(w-S*k)*(2*S*m*c2*hm_1(c2*z)+(omega_B/(1+np.exp(-y/eps))-S*c2**2*z)*hm(c2*z))

    u=(q-r)/2
    n=(n0/(2*S))*(q+r)

    n=n*np.exp(1j*k*x)
    u=u*np.exp(1j*k*x)
    v=v*np.exp(1j*k*x)

    n=np.real(n)
    u=np.real(u)
    v=np.real(v)

    sol=[n,u,v]

    return sol

#Shock Waves--------------------------------------------------------------------------------------------------------------------

def ShockWave(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,a=1,b=1):

    v=0
    alpha=omega_B*eps/S

    q=A*pow(np.cosh(y/eps),-alpha)*(x*b*np.exp(-a*x**2))/(1+b*np.exp(-a*x**2))*0.5*(np.tanh(x/0.001)+1)
    u=q/2
    n=q/2*(n0/S)

    sol=[n,u,v]
    return sol

def FullShockWave(x,y,S=1,n0=1,omega_B=1,eps=1,A=1,a=1,b=1):

    v=0
    alpha=omega_B*eps/S

    q=A*pow(np.cosh(y/eps),-alpha)*(x*b*np.exp(-a*x**2))/(1+b*np.exp(-a*x**2))
    u=q/2
    n=q/2*(n0/S)

    sol=[n,u,v]
    return sol