# -*- coding: utf-8 -*-
"""
Created on Sun Mar  3 15:44:10 2024

@author: Isaac
"""
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np



# Opening the binary file in binary mode as rb(read binary)

#f = open("135m_3hr.Lis", mode = "rb")
#f = open("135m_3hrto8hr.Lis", mode = 'rb')
f = open("135m_8hrto25hr.Lis", mode = 'rb')
 
# Reading file data with read() method
header = f.read(256)


headerformat = header[0:4]
#print(headerformat)
listdatastyle = header[4:8]
#print(listdatastyle)
styleID = int(listdatastyle[0])
#print(styleID)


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
        
        
        elif word_type == 2:
            rt_val = (data_int & 0x3FFFFFFF) #time in 10ms ticks
            rt_signals.append(rt_val)
        elif word_type == 1:
            lt_val = (data_int & 0x3FFFFFFF) #time in 10ms ticks
            lt_signals.append(lt_val)
        #interpret the data, depending on the style we get.
        #We're already in PRO format. Let's get it into binary.
        # We need the initial binary stuff.
        
        data = f.read(4)
        
        
# Closing the opened file
f.close()
print("Binary file processed")

data = {'realtime': realtimes, 'livetime': livetimes, 'adc': vals}
df = pd.DataFrame(data)


print("Transformed to dataframe")

steplen = 5100 # multiply by 10ms to see stepsize.
#100 = 1 second, 10000 = 100 seconds


deadtime_fraction = np.load('deadtime_51s_3.npy') #the 10s is nice too.

lt_fraction = 1 - deadtime_fraction


superrawfit = [] #this'll be the counts in the RoI

unc_superrawfit = []

superrawbg = [] #counts in a particular area around the RoI (background estimation)

superraw_subtracted = []

unc_superraw_subtracted = []

superrawtop = 529.6#611#529.6#255 #5 keV on each side of centroid
superrawbot = 523.65#605#523.6#245

rawbghitop = 535#616#535#265 #then we push the background 5 keV away.
rawbghibot = 538#613#538#260
rawbglotop = 518#602#518#240
rawbglobot = 515#599#515#235


bin_mult = 5.347 #more or less bins per kev - we have ADC increments of 0.2 kev-ish.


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

    


    num_bins_superraw = 0 #measure width of our RoI
    add = 0
    for i in range(round(superrawbot * 5.347) - 1, round(superrawtop * 5.347)):
        add += data_entries_1[i - 50] #add up all the columns- 50 is because our bins don't quite start at zero. maybe this ought to change.
        num_bins_superraw += 1
    
    superrawfit.append(add) #stick the total in the array



    
    num_bins_rawbg = 0
    add = 0
    
    for i in range(round(rawbghibot * 5.347) - 1, round(rawbghitop * 5.347)):
        add += data_entries_1[i-50]
        num_bins_rawbg += 1
        
    for i in range(round(rawbglobot * 5.347) - 1, round(rawbglotop * 5.347)):
        add += data_entries_1[i-50]
        num_bins_rawbg += 1
        
    superrawbg.append(add * num_bins_superraw/num_bins_rawbg) #correct for when we have a wider or narrower background section
    
    superraw_subtracted.append(superrawfit[segment_choice] - superrawbg[segment_choice])

    unc_superrawfit.append(np.sqrt(superrawfit[segment_choice]))

    unc_superraw_subtracted.append(np.sqrt(superrawfit[segment_choice] + superrawbg[segment_choice]*(1 + (num_bins_superraw/num_bins_rawbg))))


measured_activity = superraw_subtracted / lt_fraction

sigma_activity = unc_superraw_subtracted / lt_fraction


np.save('526kev_manual_51s_sigma_3.npy', sigma_activity)
np.save('526kev_manual_51s_3.npy', measured_activity)
    
#The ones we need for a half-life fit are:
#superraw_subtracted / lt_fraction
#unc_superraw_subtracted / lt_fraction
#Here we could also do some computation of the uncertainty, using Gilmore formulas. All the necessary information is here.