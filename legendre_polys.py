import numpy as np

def LegendreP(x,l,m):
    if l==0:
        if m==0:
            return 1
        
    if l==1:
        if m==0:
            return x
        elif m==1:
            return -(1-x**2)**0.5
        elif m==-1:
            return 0.5*(1-x**2)**0.5
        
    if l==2:
        if m==0:
            return 0.5*(3*x**2-1)
        elif m==1:
            return -3*x*(1-x**2)**0.5
        elif m==2:
            return 3*(1-x**2)
        elif m==-1:
            return (-1/6)*(-3*x*(1-x**2)**0.5)
        elif m==-2:
            return (1/24)*(3*(1-x**2))
        
    if l==3:
        if m==0:
            return 0.5*(5*x**3-3*x)
        if m==1:
            return 1.5*(1-5*x**2)*(1-x**2)**0.5
        if m==2:
            return 15*x*(1-x**2)
        if m==3:
            return -15*x*(1-x**2)**1.5
        if m==-1:
            return -(1/12)*(1.5*(1-5*x**2)*(1-x**2)**0.5)
        if m==-2:
            return (1/120)*(15*x*(1-x**2))
        if m==-3:
            return (-1/720)*(-15*x*(1-x**2)**1.5)
        
    if l==4:
        if m==0:
            return (1/8)*(35*x**4-30*x**2+3)
        if m==1:
            return (-5/2)*(7*x**3-3*x)*(1-x**2)**0.5
        if m==2:
            return 7.5*(7*x**2-1)*(1-x**2)
        if m==3:
            return -105*x*(1-x**2)**1.5
        if m==4:
            return 105*(1-x**2)**2
        if m==-1:
            return (-1/20)*((-5/2)*(7*x**3-3*x)*(1-x**2)**0.5)
        if m==-2:
            return (1/360)*(7.5*(7*x**2-1)*(1-x**2))
        if m==-3:
            return (-1/5040)*(-105*x*(1-x**2)**1.5)
        if m==-4:
            return (1/40320)*(105*(1-x**2)**2)
        
    if l==5:
        if m==-4:
            return 1/384*x*(-1 + x**2)**2
        if m==-3:
            return 1/384*(-1 + x**2)**(3/2)*(-1+9*x**2)
        if m==-2:
            return -(1/16)*(-1 + x**2)*(-x + 3*x**3)
        if m==-1:
            return 1/16*(np.sqrt(1 - x**2))*(1 - 14*x**2 + 21*x**4)
        if m==0:
            return 1/8*(15*x-70*x**3+63*x**5)
        if m==1:
            return (-15/8)*(1 + 21*x**4 - 14*x**2)*(1 - x**2)**0.5
        if m==2:
            return -(105/2)*(-1 + x**2)*(-x + 3*x**3)
        if m==3:
            return (-105/2)*(1-x**2)**(3/2)*(-1 + 9*x**2)
        if m==4:
            return 945*x*(-1+x**2)**2