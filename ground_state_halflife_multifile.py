# -*- coding: utf-8 -*-
"""
Created on Mon Sep 29 10:33:06 2025

@author: elect
"""

#We have a couple of tasks here.
#What is our time offset going to be?


# -*- coding: utf-8 -*-
"""
Created on Wed Sep 17 10:31:47 2025

@author: elect
"""

import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import curve_fit


#2 dimensional fitting time.

#inputs: activity and time.

#just use scipy curve.fit? 

energy = "526" #250 #608 #526

measured_activity1 = np.load(energy + "kev_manual_51s_1.npy")
sigma_measured1 = np.load(energy + "kev_manual_51s_sigma_1.npy")

measured_activity2 = np.load(energy + "kev_manual_51s_2.npy")
sigma_measured2 = np.load(energy + "kev_manual_51s_sigma_2.npy")

measured_activity3 = np.load(energy + "kev_manual_51s_3.npy")
sigma_measured3 = np.load(energy + "kev_manual_51s_sigma_3.npy")



num_segs_1 = len(measured_activity1)
num_segs_2 = len(measured_activity2)
num_segs_3 = len(measured_activity3)


segment_length = 51

offset1 = 10445

offset2 = 27740

measured_times1 = np.linspace(segment_length, segment_length*num_segs_1, num_segs_1) # these are the times (since start of counting) where peaks are measured.

measured_times2 = np.linspace(segment_length + offset1, segment_length * num_segs_2 + offset1, num_segs_2)

measured_times3 = np.linspace(segment_length + offset2, segment_length * num_segs_3 + offset2, num_segs_3)



measured_times = np.concatenate((measured_times1, measured_times2, measured_times3))

sigma_measured = np.concatenate((sigma_measured1, sigma_measured2, sigma_measured3))

measured_activity = np.concatenate((measured_activity1, measured_activity2, measured_activity3))


#Our curve fit call takes in an array of independent values and a corresponding array of dependent measurements.

#Function takes a *single value* and returns the computed amount.

#So we need to adapt this to compute for one time rather than many.


def fit_function(t, A, halflife): #this isn't a continuous function, that might not be easy?

    l = np.log(2)/(halflife) #we are always working in seconds, no?
    
    return (A/l)*(np.exp(-l*(t - segment_length)) - np.exp(-l * t))



        
#We return, I think, just a single value?

start_cutoff = 3
end_cutoff = 120

popt, pcov = curve_fit(fit_function, xdata=measured_times[start_cutoff:end_cutoff], ydata=measured_activity[start_cutoff:end_cutoff], p0 = [400, 1000], sigma = sigma_measured[start_cutoff:end_cutoff], absolute_sigma = True)#

perr = np.sqrt(np.diag(pcov))

print("Estimated half-life is " + str(round(popt[1]/3600, 4)) + " hours or "+ str(round(popt[1]/60, 4)) + " minutes or " + str(round(popt[1], 4)) + " seconds")


plt.plot(measured_times[start_cutoff:end_cutoff], fit_function(measured_times[start_cutoff:end_cutoff], popt[0], popt[1]), label = "Line of best fit", color = 'green')
plt.scatter(measured_times[start_cutoff:end_cutoff], measured_activity[start_cutoff:end_cutoff], s = 4)
plt.errorbar(measured_times[start_cutoff:end_cutoff], measured_activity[start_cutoff:end_cutoff], yerr=sigma_measured[start_cutoff:end_cutoff], fmt = 'none')

plt.ylabel("Activity (arb. scaling)")
plt.xlabel("Time since end of irradiation (s)")

plt.title("Half-life estimate: " + str(round(popt[1]/3600, 4)) + " +- " + str(round(perr[1]/3600, 4)) + " hours")