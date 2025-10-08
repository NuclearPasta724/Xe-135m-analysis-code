# -*- coding: utf-8 -*-
"""
Created on Wed Jun 11 21:11:58 2025

@author: Isaac Kelly
"""

import numpy as np
import matplotlib.pyplot as plt


#Simulation variables

dt = 1 # seconds, leave at 1.

chunksize = 200 #also in seconds - length of the spectrum segments we're comparing with

#Experiment variables

csection_xe134 = 0.25E-24 #in barns

csection_factor = 1 
csection_xe135g = 2.6E6*1E-24 #cm^2 per atom
csection_xe135m = csection_xe135g * csection_factor


k_xe135m = np.log(2)/(15.29*60)
k_xe135g = np.log(2)/(9.14 * 3600)

flux = 2E12 * (1/9) #n/cm^2/s

xe134_samplesize = 6.02E23 * 0.0067 * 0.1 #150ml of gas at STP - we'll assume this is true. #actually it's just 15ml !!!!!

iyr_xe134 = 0.0192



time_irradiation = 105
time_counting = 12000
countstart = 1151 #we sure hope - this is from SoI to SoC
countend = 10355 + countstart


#see spreadsheets
eff_527 = 0.00484
eff_250 = 0.00892
eff_787 = 0.0035

#load up the saved deadtime info
deadtime_fraction = np.load('deadtime_200s.npy')

steps = int((time_irradiation + time_counting)/dt)



num_xe134_atoms = np.zeros(steps)
num_xe135g_atoms = np.zeros(steps)
num_xe135m_atoms = np.zeros(steps)
num_cs135m_atoms = np.zeros(steps)

num_xe134_captures = np.zeros(steps)
num_xe135g_captures = np.zeros(steps)
num_xe135m_captures = np.zeros(steps)

num_xe134_decays = np.zeros(steps)
num_xe135g_decays = np.zeros(steps)
num_xe135m_decays = np.zeros(steps)


num_527_gammas = np.zeros(steps) # from 135mXe IT - 80% ish
num_250_gammas = np.zeros(steps) # from 135Xe beta-minus - 96% ish
num_787_gammas = np.zeros(steps) # from 135mXe beta-minus - 0.0044% give or take



num_xe134_atoms[0] = xe134_samplesize

#Euler method to get an accurate simulation
for i in range(steps-1):
    if (i * dt) <= time_irradiation: #during irradiation we have capture reactions
        beamon = True
        num_xe134_captures[i] = num_xe134_atoms[i] * csection_xe134 * flux * dt
        num_xe135g_captures[i] = num_xe135g_atoms[i] * csection_xe135g * flux * dt
        num_xe135m_captures[i] = num_xe135m_atoms[i] * csection_xe135m * flux * dt
    else:
        beamon = False #we'll execute similar steps. just capture = 0.
    
    num_xe135g_decays[i] = num_xe135g_atoms[i] * k_xe135g * dt 
    num_xe135m_decays[i] = num_xe135m_atoms[i] * k_xe135m * dt
    
    num_xe134_atoms[i+1] = num_xe134_atoms[i] - num_xe134_captures[i]
    num_xe135g_atoms[i+1] = num_xe135g_atoms[i] - num_xe135g_decays[i] + (num_xe134_captures[i] * (1 - iyr_xe134)) + num_xe135m_decays[i] - num_xe135g_captures[i]
    num_xe135m_atoms[i+1] = num_xe135m_atoms[i] - num_xe135m_decays[i] + (num_xe134_captures[i] * (iyr_xe134)) - num_xe135m_captures[i]


# Our counting starts at t = countstart. So from countstart onward, we are summing together the gammas detected, then multiplying by deadtime for that time period.
#Hope it works!

num_527_gammas = num_xe135m_decays
num_250_gammas = num_xe135g_decays


num_chunks = round((countend - countstart)/chunksize) - 1

act_sim_527 = np.zeros(num_chunks)


for i in range(num_chunks):
    index = countstart + (i * chunksize) #start of counting chunk
    act_sim_527[i] = np.sum(num_527_gammas[index:(index + 200)]) #starting at 0, going up in increments of 200
    #print(index)
    #now we have to make sure the deadtimes line up right. hmm.




atom_ratio = num_xe135m_atoms / num_xe135g_atoms
#plt.plot(num_xe135g_atoms, label = "xe135g atoms")
#plt.plot(num_xe135m_atoms, label = "xe135m atoms")

#plt.plot(atom_ratio)
#plt.legend()


num_counts_527 = np.sum(num_527_gammas[countstart:countend]) * eff_527

num_counts_250 = np.sum(num_250_gammas[countstart:countend]) * eff_250
