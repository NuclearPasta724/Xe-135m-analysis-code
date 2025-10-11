# -*- coding: utf-8 -*-
"""
Created on Sun Mar  3 15:44:10 2024

@author: Isaac
"""
import pandas as pd
import numpy as np


#this is our attempt to read the list file, see what's inside it.

 
# Opening the binary file in binary mode as rb(read binary)

f = open("C:\\Users\\lozin\\OneDrive - The University of Texas at Austin\\NETL Xe 135m\\Eu152broadening\\SecondRun_duringwhichpeakbroadened.Lis", mode = "rb")
#f= open("Overnight Count 2D stand tPNT list.Lis", mode = "rb")

 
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
deadtime_percent = []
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

#Transform the arrays into a dataframe - this lets us use some powerful tools from the Pandas library.
df = pd.DataFrame(data)
print("Transformed to dataframe")

steplen = 51000 # multiply by 10ms to see stepsize.
#100 = 1 second, 10000 = 100 seconds
# change depending on amount of time recorded in file

bin_mult = 5.347 #more or less bins per kev - we have ADC increments of 0.2 kev-ish.

bins = np.linspace(np.min(vals), np.max(vals), int((np.max(vals) - np.min(vals)) * counts_per_kev)) # setting up for our 0.2-wide bins
binscenters = np.linspace(np.min(vals) + 0.095, np.max(vals) - 0.095, int((np.max(vals) - np.min(vals)) * counts_per_kev) - 1) #offset the first one just a little?


for segment_choice in range(int(max(df['realtime'])/(steplen * 10000000))):
    #Split the dataframe into chunks.
    #For each time chunk, we select the lines in which the realtime is in a given range.
    gauss_target = df.loc[(df['realtime'] > 10000000 * steplen * segment_choice) & (df['realtime'] < 10000000 * steplen * (segment_choice + 1))]


    #Now we make a histogram out of our data - faster computations!
    data_entries_1, bins_1 = np.histogram(gauss_target['adc'], bins=bins)
    
    #now we save them (in the specified location)
    
    f = open("C:\\Users\\lozin\\OneDrive - The University of Texas at Austin\\NETL Xe 135m\\saved spectra\\testing_saved_spectrum_{}.spec".format(segment_choice), "w")
    for i in range(len(data_entries_1)):
        f.write(str(round(binscenters[i], 3)) + " " + str(data_entries_1[i]) + "\n")
    f.close()

print("End")