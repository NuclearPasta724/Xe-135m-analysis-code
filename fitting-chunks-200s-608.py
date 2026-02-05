# -*- coding: utf-8 -*-
"""
Created on Wed Jul  9 19:04:42 2025

@author: elect
"""

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import LogNorm


counts_526_lt = np.array([79157.8918973 , 79319.13915343, 78770.69788322, 78696.84694683, #data goes in here, deadtime corrected
       79238.51666748, 77913.80532369, 77827.29316656, 77836.12024308,
       77012.77567329, 77667.88866138, 76567.13714738, 76696.62643739,
       76545.72114287, 75834.00751568, 75445.78219986, 75289.25039359,
       74788.6258281 , 74351.33172819, 74679.89488358, 74316.1577032 ,
       73785.35079837, 73592.98069575, 73353.76683938, 72978.10158011,
       72549.64882679, 72291.69102213, 72096.83854291, 71393.10832446,
       71093.01024907, 71269.33867239, 71163.81163613, 70491.55183129,
       70213.80537606, 69918.58232861, 69743.34237061, 69778.41520984,
       68157.34509695, 67969.60597609, 68212.99320532, 67870.02166007,
       67713.22572778, 67627.63662626, 68103.86529445, 66969.68876419,
       66822.87642781, 66641.27596205, 65982.68889334, 65970.88026929,
       65867.12772612, 65443.3324125 , 65002.67234759])

sigma_526 = np.sqrt(counts_526_lt)/counts_526_lt #just sqrt-n for now as background is minimal contribution
"""np.array([0.003943818240439326,
 0.003933558209602161,
 0.003928202749931147,
 0.00394318917782082,
 0.0038711508081491295,
 0.003981839924633229,
 0.003957902079327789,
 0.003913551840413312,
 0.003921573373873101,
 0.003938709614951016,
 0.003939792434337539,
 0.00397733644512084,
 0.003980869702002647,
 0.003955012208441355,
 0.004005541995248805,
 0.0040115188460427996,
 0.0040244733921854965,
 0.003983352656580133,
 0.003990662153995504,
 0.003979601517414153,
 0.003987471904497316,
 0.004060063880920669,
 0.004065851245612401,
 0.004000930342575411,
 0.004022521414862186,
 0.004021432068869969,
 0.00404518898780137,
 0.004052742374513335,
 0.004065447627468536,
 0.004118578585503938,
 0.004138803722498013,
 0.004117829495185328,
 0.004064432845619634,
 0.004140265192567,
 0.004211669063744963,
 0.004243521453347084,
 0.004391853888088338,
 0.004383268175670814,
 0.00421533491883915,
 0.004222603418752466,
 0.0041226652704499985,
 0.00416024435749396,
 0.0041510703082056274,
 0.0042565236285300985,
 0.00424189971921379,
 0.004240283886591994,
 0.004222684409625505,
 0.00430905651667957,
 0.00429682289418127,
 0.004320701628141758,
 0.004264712014037111])"""


time_meas = np.linspace(200, 51*200, 51) # these are the times (since start of counting) where peaks are measured.


num_segs = 51

act_sim = np.zeros(num_segs)





A_0_center = 400#359.5 #50.647
l_center = 568 #minutes !!! 


num_avals = 100
num_lvals = 100

A_0_range = 1
l_range = 10 #this is the x axis

avals = np.linspace(A_0_center - A_0_range, A_0_center + A_0_range, num_avals)
lvals = np.linspace(l_center - l_range, l_center + l_range, num_lvals)


def run_sim(A_0, halflife):
    l = np.log(2)/(halflife*60) #halflife is fed in in seconds
    for i in range(num_segs):#we'll simulate the activity within each time period - this ought to work!
        act_sim[i] = (A_0/l)*(np.exp(-l*(time_meas[i] - 200)) - np.exp(-l * time_meas[i]))


    chisquare_basic = 0

    for i in range(num_segs):
        term = ((counts_526_lt[i] - act_sim[i])**2)/((sigma_526[i] * counts_526_lt[i])**2) #add or subtract the _lt as necessary.
        chisquare_basic += term
    return chisquare_basic

"""
plt.scatter(time_meas, act_sim, color = 'green')
plt.scatter(time_meas, counts_526, color = 'blue')
plt.errorbar(time_meas, counts_526, yerr = counts_526 * sigma_526, color = 'blue')
plt.yscale('log')
"""



chisquaredvals = np.zeros((num_avals, num_lvals))

for i in range(num_avals):
    for j in range(num_lvals):
        chisquaredvals[i][j] = run_sim(avals[i], lvals[j])

plt.imshow(chisquaredvals, norm=LogNorm())#cmap='gray', 
print(np.argmin(chisquaredvals))
print(np.min(chisquaredvals))

def plot_sim(A_0, halflife):
    l = np.log(2)/(halflife*60) #halflife is fed in in minutes
    for i in range(num_segs):#we'll simulate the activity within each time period - this ought to work!
        act_sim[i] = (A_0/l)*(np.exp(-l*(time_meas[i] - 200)) - np.exp(-l * time_meas[i]))

    plt.plot(time_meas, act_sim)