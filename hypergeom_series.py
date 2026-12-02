import numpy as np
import math
from scipy.special import gamma

def PochSymbol(x,n):
    """result=x
    if n==0:
        result=1

    else:
        for i in range(1,n+1):
            result=result*(result+i)"""
    #result=complex(math.gamma(x+n)/math.gamma(x))
    result=gamma(x+n)/gamma(x)
    #result=math.gamma(x+1)/math.gamma(x-n+1)

    return result

def Hypergeometric2F1(a,b,c,z,n=3):
    result=0
    
    for i in range(0,n):
        result=result+(PochSymbol(a,i)*PochSymbol(b,i)/PochSymbol(c,i))*((z**i)/math.factorial(i))

    return result