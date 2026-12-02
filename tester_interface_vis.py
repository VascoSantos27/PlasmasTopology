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
import classes as cl

#Method to transpose the matrices
def transpose_matrix(matrix):
    # Use list comprehension to transpose the matrix
    transposed = [[matrix[row][col] for row in range(len(matrix))] for col in range(len(matrix[0]))]
    return transposed

#Kelvin Mode
"""funcn=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_0.9999999999988686_k_1.0_μ^2_-9.000000000002263.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_0.9999999999988686_k_1.0_μ^2_-9.000000000002263.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_0.9999999999988686_k_1.0_μ^2_-9.000000000002263.h5")[2]
string="kelvin"
"""
#Upper Yanai Mode
"""funcn=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_2.062539962284693_k_1.0_μ^2_-5.745928903978657.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_2.062539962284693_k_1.0_μ^2_-5.745928903978657.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_2.062539962284693_k_1.0_μ^2_-5.745928903978657.h5")[2]
string="yanaiupper"
"""
#Lower Yanai Mode
"""funcn=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_-1.0664456707095307_k_1.0_μ^2_-8.8626936314249.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_-1.0664456707095307_k_1.0_μ^2_-8.8626936314249.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_-1.0664456707095307_k_1.0_μ^2_-8.8626936314249.h5")[2]
string="yanailower"
"""
#Rossby Mode
"""funcn=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_-0.19454166382913352_k_1.0_μ^2_-9.962153541034592.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_-0.19454166382913352_k_1.0_μ^2_-9.962153541034592.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_-0.19454166382913352_k_1.0_μ^2_-9.962153541034592.h5")[2]
string="rossby1"
"""
#Rossby2
"""funcn=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_-0.08418085166625476_k_1.0_μ^2_-9.992913584212744.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_-0.08418085166625476_k_1.0_μ^2_-9.992913584212744.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_-0.08418085166625476_k_1.0_μ^2_-9.992913584212744.h5")[2]
string="rossby2"
"""
#Rossby3
"""funcn=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_-0.04063613542796124_k_1.0_μ^2_-9.99834870449748.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_-0.04063613542796124_k_1.0_μ^2_-9.99834870449748.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_-0.04063613542796124_k_1.0_μ^2_-9.99834870449748.h5")[2]
string="rossby3"
"""
#Upper Poincaré Mode (center)
"""funcn=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_2.6535759170511555_k_1.0_μ^2_-2.9585348524461192.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_2.6535759170511555_k_1.0_μ^2_-2.9585348524461192.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_2.6535759170511555_k_1.0_μ^2_-2.9585348524461192.h5")[2]
string="poincareupper_center"
"""
"""#Lower Poincaré Mode (center)
funcn=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_-2.4706502830903396_k_1.0_μ^2_-3.8958871786656246.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_-2.4706502830903396_k_1.0_μ^2_-3.8958871786656246.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_-2.4706502830903396_k_1.0_μ^2_-3.8958871786656246.h5")[2]
string="poincarelower_center"
"""
"""#Lower Poincaré Mode2 (center)
funcn=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_-2.8527929209586236_k_1.0_μ^2_-1.8615725501283649.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_-2.8527929209586236_k_1.0_μ^2_-1.8615725501283649.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi,ymax=np.pi,nx=200,ny=200,path="../modeprofiles_vis/modedata_ω_-2.8527929209586236_k_1.0_μ^2_-1.8615725501283649.h5")[2]
string="poincarelower_center2"
"""
"""#Anti-Kelvin (right-side)
funcn=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-8.000000000152738_k_8.0_μ^2_54.00000000244381.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-8.000000000152738_k_8.0_μ^2_54.00000000244381.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-8.000000000152738_k_8.0_μ^2_54.00000000244381.h5")[2]
string="antikelvin_right"
"""
#Anti-Kelvin (left side)
"""funcn=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_8.000000000152758_k_-8.0_μ^2_54.000000002444125.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_8.000000000152758_k_-8.0_μ^2_54.000000002444125.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_8.000000000152758_k_-8.0_μ^2_54.000000002444125.h5")[2]
string="antikelvin_left"
"""
#Anti-Yanai (right-side)
"""funcn=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-9.120785228614057_k_8.0_μ^2_73.18872318650438.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-9.120785228614057_k_8.0_μ^2_73.18872318650438.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-9.120785228614057_k_8.0_μ^2_73.18872318650438.h5")[2]
string="antiyanai_right"
"""
#Upper Poincaré (right-side)
"""funcn=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_9.270558973125874_k_8.0_μ^2_75.94326367420467.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_9.270558973125874_k_8.0_μ^2_75.94326367420467.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_9.270558973125874_k_8.0_μ^2_75.94326367420467.h5")[2]
string="poincareupper_right"
"""

#Lower Poincaré (right-side)
"""funcn=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-10.161931950903046_k_8.0_μ^2_93.26486097478418.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-10.161931950903046_k_8.0_μ^2_93.26486097478418.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-10.161931950903046_k_8.0_μ^2_93.26486097478418.h5")[2]
string="poincarelower_right"
"""

#Upper Poincaré (right-side)2
funcn=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_10.387313647735455_k_8.0_μ^2_97.89628481643125.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_10.387313647735455_k_8.0_μ^2_97.89628481643125.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_10.387313647735455_k_8.0_μ^2_97.89628481643125.h5")[2]
string="poincareupper_right2"

#Lower Poincaré (right-side)2
"""funcn=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-11.081636800702361_k_8.0_μ^2_112.80267418268086.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-11.081636800702361_k_8.0_μ^2_112.80267418268086.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-11.081636800702361_k_8.0_μ^2_112.80267418268086.h5")[2]
string="poincarelower_right2"
"""
#Upper Poincaré (right-side)3
"""funcn=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_11.323899679542997_k_8.0_μ^2_118.23070395235399.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_11.323899679542997_k_8.0_μ^2_118.23070395235399.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_11.323899679542997_k_8.0_μ^2_118.23070395235399.h5")[2]
string="poincareupper_right3"
"""
"""#Lower Poincaré (right-side)3
funcn=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-11.836230169478398_k_8.0_μ^2_130.09634462487062.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-11.836230169478398_k_8.0_μ^2_130.09634462487062.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-11.836230169478398_k_8.0_μ^2_130.09634462487062.h5")[2]
string="poincarelower_right3"
"""
"""#Upper Poincaré (right-side)4
funcn=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_12.045384622303958_k_8.0_μ^2_135.09129069923665.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_12.045384622303958_k_8.0_μ^2_135.09129069923665.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_12.045384622303958_k_8.0_μ^2_135.09129069923665.h5")[2]
string="poincareupper_right4"
"""
#Lower Poincaré (right-side)4
"""funcn=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-12.376493862620901_k_8.0_μ^2_143.17760033149284.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-12.376493862620901_k_8.0_μ^2_143.17760033149284.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-12.376493862620901_k_8.0_μ^2_143.17760033149284.h5")[2]
string="poincarelower_right4"
"""

#Upper Poincaré (right-side)5
"""funcn=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_12.509025186058393_k_8.0_μ^2_146.47571110544322.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_12.509025186058393_k_8.0_μ^2_146.47571110544322.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=8.0,path="../ModeStructure/modestructure_odd/modedata_ω_12.509025186058393_k_8.0_μ^2_146.47571110544322.h5")[2]
string="poincareupper_right5"
"""

#Anti-Yanai (left-side)
"""funcn=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_9.120785228614071_k_-8.0_μ^2_73.18872318650463.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_9.120785228614071_k_-8.0_μ^2_73.18872318650463.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_9.120785228614071_k_-8.0_μ^2_73.18872318650463.h5")[2]
string="antiyanai_left"
"""
#Lower Poincaré (left-side)
"""funcn=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-9.270558973125866_k_-8.0_μ^2_75.9432636742045.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-9.270558973125866_k_-8.0_μ^2_75.9432636742045.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-9.270558973125866_k_-8.0_μ^2_75.9432636742045.h5")[2]
string="poincarelower_left"
"""
#Lower Poincaré (left-side)2
"""funcn=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-10.387313647735459_k_-8.0_μ^2_97.89628481643132.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-10.387313647735459_k_-8.0_μ^2_97.89628481643132.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-10.387313647735459_k_-8.0_μ^2_97.89628481643132.h5")[2]
string="poincarelower_left2"
"""
#Lower Poincaré (left-side)3
"""funcn=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-11.323899679542912_k_-8.0_μ^2_118.23070395235206.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-11.323899679542912_k_-8.0_μ^2_118.23070395235206.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-11.323899679542912_k_-8.0_μ^2_118.23070395235206.h5")[2]
string="poincarelower_left3"
"""
#Lower Poincaré (left-side)4
"""funcn=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-12.045384622304029_k_-8.0_μ^2_135.09129069923839.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-12.045384622304029_k_-8.0_μ^2_135.09129069923839.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-12.045384622304029_k_-8.0_μ^2_135.09129069923839.h5")[2]
string="poincarelower_left4"
"""
#Lower Poincaré (left-side)5
"""funcn=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-12.50902518605823_k_-8.0_μ^2_146.47571110543913.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-12.50902518605823_k_-8.0_μ^2_146.47571110543913.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_-12.50902518605823_k_-8.0_μ^2_146.47571110543913.h5")[2]
string="poincarelower_left5"
"""
#Upper Poincaré (left-side)1
"""funcn=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_10.16193195090302_k_-8.0_μ^2_93.26486097478364.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_10.16193195090302_k_-8.0_μ^2_93.26486097478364.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_10.16193195090302_k_-8.0_μ^2_93.26486097478364.h5")[2]
string="poincareupper_left"
"""
#Upper Poincaré (left-side)2
"""funcn=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_11.081636800702539_k_-8.0_μ^2_112.8026741826848.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_11.081636800702539_k_-8.0_μ^2_112.8026741826848.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_11.081636800702539_k_-8.0_μ^2_112.8026741826848.h5")[2]
string="poincareupper_left2"
"""
#Upper Poincaré (left-side)3
"""funcn=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_11.836230169478393_k_-8.0_μ^2_130.0963446248705.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_11.836230169478393_k_-8.0_μ^2_130.0963446248705.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_11.836230169478393_k_-8.0_μ^2_130.0963446248705.h5")[2]
string="poincareupper_left3"
"""

#Upper Poincaré (left-side)4
"""funcn=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_12.376493862620029_k_-8.0_μ^2_143.17760033147124.h5")[0]
funcu=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_12.376493862620029_k_-8.0_μ^2_143.17760033147124.h5")[1]
funcv=ini.ReadReconstructedMode(xmax=np.pi/8.0,ymax=np.pi,nx=200,ny=200,k=-8.0,path="../ModeStructure/modestructure_odd/modedata_ω_12.376493862620029_k_-8.0_μ^2_143.17760033147124.h5")[2]
string="poincareupper_left4"
"""

funcn=np.real(funcn)
funcu=np.real(funcu)
funcv=np.real(funcv)

for line in funcn:
    indexes=np.where(np.isnan(line))
    for i in indexes:
        line[i] = 0.0
for line in funcu:
    indexes=np.where(np.isnan(line))
    for i in indexes:
        line[i] = 0.0
for line in funcv:
    indexes=np.where(np.isnan(line))
    for i in indexes:
        line[i] = 0.0

funcn=funcn/np.max(np.abs(funcn))
funcv=-funcv

fig,ax=plt.subplots(1,1,figsize=(15,12))
xs=np.linspace(-np.pi,np.pi,200)
ys=np.linspace(-np.pi,np.pi,200)
print(funcn[0])
plt.imshow(transpose_matrix(funcn)[::-1],extent=(-np.pi,np.pi,-np.pi,np.pi),aspect=1.0,cmap='RdYlBu_r')
cbar=plt.colorbar()
plt.clim(-1,1)
cbar.ax.set_title('$n/n_{max}$',fontsize=20)
datau = funcu
datav = (-1)*funcv
datau=transpose_matrix(datau)
datav=transpose_matrix(datav)
U=[]
V=[]
for row in datau[::5]:
    U.append(row[::5])
for row in datav[::5]:
    V.append(row[::5])
X, Y = np.meshgrid(np.linspace(-np.pi, np.pi, 40,endpoint=False), np.linspace(-np.pi, np.pi, 40,endpoint=False))
plt.quiver(X, Y, U, V, color='black',pivot="mid",scale=10)
plt.xlabel("$x/\epsilon$",size=20)
plt.ylabel("$y/\epsilon$",size=20)
plt.xticks(np.asarray(np.linspace(float(-np.pi), float(np.pi),7)),fontsize=10)
plt.yticks(np.asarray(np.linspace(float(-np.pi), float(np.pi),7)),fontsize=10)
plt.plot([-np.pi+0.01,np.pi-0.01],[np.arctanh(0.95),np.arctanh(0.95)],color="green",linestyle="dashed",linewidth=2)
plt.plot([-np.pi+0.01,np.pi-0.01],[-np.arctanh(0.95),-np.arctanh(0.95)],color="green",linestyle="dashed",linewidth=2)
plt.plot([-np.pi+0.01,np.pi-0.01],[0,0],color="darkred",linestyle="dashed",linewidth=2)
plt.tight_layout()
#plt.show()
plt.savefig("../modeprofiles_vis/"+string+".png")