# -*- coding: utf-8 -*-
"""
Created on Sun Mar  3 15:44:10 2024

@author: Isaac
"""
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from scipy.optimize import curve_fit



# Opening the binary file in binary mode as rb(read binary)
file = input("Input file directory: ")
f= open(file, mode = "rb")

 
# Reading file data with read() method
header = f.read(256)


headerformat = header[0:4]
listdatastyle = header[4:8]
styleID = int(listdatastyle[0])


starttime = header[8:16]
address = header[16:96]
mcb_style = header[96:105]

energy_unit = header[202:206]


vals = []
realtimes = []
livetimes = []

rt_val = 0
lt_val = 0

rt_signals = []
lt_signals = []

counts_per_kev = 5.347





if (styleID == 2): #we're in PRO list format.
    data = f.read(4)
    while data:
        data_int = data[0] + (data[1] * 256) + (data[2] * 256 * 256) + (data[3] * 256 * 256 * 256)
        #based on the first 2 bits, we decide the type.
        word_type = (data_int & 0xC0000000) >> 30
        if word_type == 3:
            adc_val = (data_int & 0x3FFF0000) >> 16
            #print(adc_val)
            vals.append(adc_val/counts_per_kev)
            adc_time = (data_int & 0xFFFF) * 200 #this is in ns
            #print(adc_time)
            real_time = adc_time + (rt_val * 1E7)#also in ns
            realtimes.append(real_time)
            live_time = adc_time + (lt_val * 1E7)
            livetimes.append(live_time)
        #interpret the data, depending on the style we get.
        #We're already in PRO format. Let's get it into binary.
        # We need the initial binary stuff.
        elif word_type == 2:
            rt_val = (data_int & 0x3FFFFFFF) #time in 10ms ticks
            rt_signals.append(rt_val)
        elif word_type == 1:
            lt_val = (data_int & 0x3FFFFFFF) #time in 10ms ticks
            lt_signals.append(lt_val)
        data = f.read(4)
# Closing the opened file
f.close()
print("Binary file processed")

data = {'realtime': realtimes, 'livetime': livetimes, 'adc': vals}
df = pd.DataFrame(data)
print("Transformed to dataframe")

steplen = 5100 # multiply by 10ms to see stepsize.
#100 = 1 second, 10000 = 100 seconds

npy_file = input("Input directory of numpy file: ")
deadtime_fraction = np.load(npy_file) #the 10s is nice too.

lt_fraction = 1 - deadtime_fraction



background_587total = [] #counting up the background for pre-fit subtraction
signal_587_raw = [] #raw signal in Gaussian RoI
background_587_raw = [] #recounting background around fitted Gaussian
unc_587 = [] #raw signal uncertainty
signal_gilmore_587 = [] #final signal with background subtracted
sigma_gilmore_587 = [] #uncertainty in final signal (fractional)


centers = [] #debug info
widths = []


bin_mult = 5.347 #more or less bins per kev - we have ADC increments of 0.2 kev-ish.



def fit_function(x, B, mu, sigma): #a Gaussian for fitting by Scipy
    return (B * np.exp(-1.0 * (x - mu)**2 / (2 * sigma**2)))

bins = np.linspace(np.min(vals), np.max(vals), int((np.max(vals) - np.min(vals)) * counts_per_kev)) # setting up for our 0.2-wide bins
binscenters = np.linspace(np.min(vals) + 0.095, np.max(vals) - 0.095, int((np.max(vals) - np.min(vals)) * counts_per_kev) - 1) #offset the first one just a little?


xspace = np.linspace(min(bins), max(bins), len(bins) * 5) #for illustrating the Gaussian fit - not very important


man_choice = 20

manual = False

for segment_choice in range (int(max(df['realtime'])/(steplen * 10000000))):
    
    if manual:
        segment_choice = man_choice
   
    gauss_target = df.loc[(df['realtime'] > 10000000 * steplen * segment_choice) & (df['realtime'] < 10000000 * steplen * (segment_choice + 1))]


    
    #Now we make a histogram out of our data - faster computations!
    data_entries_1, bins_1 = np.histogram(gauss_target['adc'], bins=bins)

    
    #Parameters for background estimation
    bg_width_587 = 5
    bg_sigma_587 = 1.0
    bg_center_587 = 526.5 ###IMPORTANT: Change to estimated peak centroid before running.
    
    
    #Choosing a background section for subtraction. We choose the range between (center + estimated width) --> (center + estimated width * 3/2)
    bg_587hi = len(gauss_target.loc[(gauss_target['adc'] > (bg_center_587 + (bg_sigma_587 * bg_width_587))) & (gauss_target['adc'] < (bg_center_587 + (bg_sigma_587 * bg_width_587 * 1.5)))])
    #Similar on the low side - we want to cover 3.3 sigma total to approximately equal the width of the Gaussian.
    bg_587lo = len(gauss_target.loc[(gauss_target['adc'] > (bg_center_587 - (bg_sigma_587 * bg_width_587 * 1.5))) & (gauss_target['adc'] < (bg_center_587 - (bg_sigma_587 * bg_width_587)))])
    background_587total.append(bg_587hi + bg_587lo)
    background_587perbin = background_587total[segment_choice] / (bg_width_587 * bin_mult * bg_sigma_587)
    
    no_background_587 = data_entries_1 - background_587perbin
    
    
    #subtract the background before fitting! A better Gaussian - fit fails in some cases without this!
    popt3, pcov3 = curve_fit(fit_function, xdata=binscenters, ydata=no_background_587, p0 = [200000, 526, 0.3]) ##Second param in p0 is estimated centroid!!!
    
    
    sigma_587 = abs(popt3[2])
    center_587 = popt3[1]
    
    
    #setting up the correct range for integration
    emax_587 = center_587 + (sigma_587 * 1.6449) #we go 1.6499 standard deviations from the center, this is what, the 90% threshold?
    emin_587 = center_587 - (sigma_587 * 1.6449) #each way of course.

    
    
    #actually integrating both signals and background from original histogram!
    num_bins_587 = 0
    add = 0
    for i in range(round(emin_587 * 5.347) - 1, round(emax_587 * 5.347)): #convert energy to channel ID
        add += data_entries_1[i - 50] #50 bins might work - let's hope!!!
        num_bins_587 += 1
        
        
    signal_587_raw.append(add) #now we actually count up the counts in the RoI.
    
    centers.append(center_587)
    widths.append(sigma_587)
    
    
    add = 0
    
    bgtot_587 = 0
    add = 0
    bgtopstart_587 = emax_587 + (5 * sigma_587)
    bgbotstart_587 = emin_587 - (5 * sigma_587)
    bgmax_587 = bgtopstart_587 + (sigma_587 * 1.6449 * 2) #does this need adjusting? let's see if it's level.
    bgmin_587 = bgbotstart_587 - (sigma_587 * 1.6449 * 2) #it's definitely not level, we need a 2 side subtraction here!
    
    num_bins_587bg = 0
    for i in range(round(bgtopstart_587 * 5.347) - 1, round(bgmax_587 * 5.347)): #convert energy to channel ID
        add += data_entries_1[i - 50]
        num_bins_587bg += 1
    bgtot_587 += add
    
    add = 0
    for i in range(round(bgmin_587 * 5.347) - 1, round(bgbotstart_587 * 5.347)): #convert energy to channel ID
        add += data_entries_1[i - 50]
        num_bins_587bg += 1
    
    bgtot_587 += add

    background_587_raw.append(bgtot_587 * num_bins_587 / num_bins_587bg) #estimated counts under peak
        
    
    unc_587 = np.sqrt(signal_587_raw[segment_choice] + (num_bins_587**2)*(background_587_raw[segment_choice])/(4*(num_bins_587bg/2)**2))


    signal_gilmore_587.append((signal_587_raw[segment_choice] - background_587_raw[segment_choice])) #subtracting background from final signal
    
    sigma_gilmore_587.append(unc_587/(signal_gilmore_587[segment_choice]))



#many options to graph.
"""
#this one is the raw histogram, then the background subtracted one and the fitted function.
plt.bar(binscenters, data_entries_1, width=bins[1] - bins[0], color='orange', label=r'Histogram entries')
plt.plot(xspace, fit_function(xspace, *popt3) + 0.1, color = 'blue', linewidth=2.5, label=r'Fitted function - background subtracted')
plt.ylim(0.1)
plt.yscale('log')

plt.bar(binscenters, no_background_587, width=bins[1] - bins[0], color='navy', label=r'Histogram entries - background subtracted')

"""





#signal, deadtime corrected.
plt.plot(signal_gilmore_587, label = "raw rate")
plt.plot(signal_gilmore_587 / lt_fraction, label = "deadtime corrected") #this is corrected for deadtime - we'll see...
plt.xlabel("time x 200 seconds")
plt.ylabel("counts")
plt.yscale('log')
plt.title("608 keV count rate versus time - deadtime demonstration")
plt.legend()
