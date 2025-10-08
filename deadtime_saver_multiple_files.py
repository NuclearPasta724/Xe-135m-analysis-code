# -*- coding: utf-8 -*-
"""
Created on Sun Mar  3 15:44:10 2024

@author: Isaac
"""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Lists outside the loop
old_dt_percent = []
dt_fraction = []
lt_fraction = []
unc_lt = []
    
loop_count = 0
counts_per_kev = 5.07

files = ""
file_list = []
while files != "No more":
    files = input("Input directory of the file(s) you wish to plot. Once done, " \
                  "type \"No more\". ")
    if files == "No more":
        print(f"Number of files: {len(file_list)}")
    else:
        file_list.append(files)

for item in file_list:
    loop_count += 1
    # Opening the binary file in binary mode as rb (read binary)
    f = open(item, mode = "rb")


    #SDS50-21224178-201
    #40min-89m-postexposure
     
    # Reading file data with read() method
    # reads the whole 256-byte header
    # header becomes a string of 256 bytes from the file
    header = f.read(256)

    #Debugging data from list file
    # [#:#] corresponds to the byte number in the string called header
    # refer to pdf sent by Isaac
    
    headerformat = header[0:4]
    listdatastyle = header[4:8]
    styleID = int(listdatastyle[0])


    starttime = header[8:16]
    address = header[16:96]
    mcb_style = header[96:105]

    energy_unit = header[202:206]



    vals = [] # assigning [] creates an empty list
    realtimes = []
    livetimes = []
    deadtime_percent = []
    rt_val = 0
    lt_val = 0

    rt_signals = []
    lt_signals = []


    if (styleID == 2): #we're in PRO list format - this is what we expect
        # data becomes a string of 4 bytes
        # reads the first 4 bytes after the header
        data = f.read(4)
        while data: # == True
            # data_int is a number derived from data
            data_int = data[0] + (data[1] * 256) + (data[2] * 256 * 256) + \
                       (data[3] * 256 * 256 * 256)
            #based on the first 2 bits, we decide the type.
            # & is a bitwise AND operator - translates the numbers to
            # binary and moves along bit by bit - if both bits are 1,
            # resulting bit is 1
            # 0x signals hex number
            # >> 30 shifts the bits of the resulting number 30 digits right
            # C0000000 = 11000000 00000000 00000000 00000000
            word_type = (data_int & 0xC0000000) >> 30 
            if word_type == 3:
                # 3fff0000 = 00111111 11111111 00000000 00000000
                adc_val = (data_int & 0x3FFF0000) >> 16 
                vals.append(adc_val/counts_per_kev)
                # ffff = 11111111 11111111
                adc_time = (data_int & 0xFFFF) * 200 #this is in ns
                real_time = adc_time + (rt_val * 1E7)#also in ns
                realtimes.append(real_time)
                live_time = adc_time + (lt_val * 1E7) # 1*10**7
                livetimes.append(live_time)
            elif word_type == 2:
                # 3fffffff = 00111111 11111111 11111111 11111111
                rt_val = (data_int & 0x3FFFFFFF) #time in 10ms ticks
                rt_signals.append(rt_val)
            elif word_type == 1:
                lt_val = (data_int & 0x3FFFFFFF) #time in 10ms ticks
                lt_signals.append(lt_val)
            #interpret the data, depending on the style we get.
            #We're already in PRO format. Let's get it into binary.
            # We need the initial binary stuff.
            
            # reads next 4 bytes and loops until end of file
            data = f.read(4)
    # Closing the opened file
    f.close()
    print(f"File {loop_count} has been read")

    steplen = 5000 # time segment length in 10ms

    #Calculate deadtime
    
    #going through the real time that has passed
    for i in range(int(max(rt_signals)/steplen)):
        #find the closest possible realtime marker
        # searches through the list rt_signals and finds the index where
        # (i * steplen) should be inserted to keep the list sorted
        idx = np.searchsorted(rt_signals, (i * steplen)) 
        #find corresponding livetime and evaluate the ratio
        # deadtime = 1 - livetime
        val = (1 - ((lt_signals[idx + steplen] - lt_signals[idx])/ \
                (rt_signals[idx + steplen] - rt_signals[idx])))
        #that's the deadtime!
        dt_fraction.append(val)
        
        #calculate livetime easily the same way
        val = ((lt_signals[idx + steplen] - lt_signals[idx])/ \
               (rt_signals[idx + steplen] - rt_signals[idx]))
        # this is fraction of livetime per deadtime
        lt_fraction.append(val)
        unc_lt_item = val * (np.sqrt((11/(rt_signals[idx + steplen] - \
                      rt_signals[idx]))**2 + (1 / ((lt_signals[idx + steplen] \
                      - lt_signals[idx])))**2))
        unc_lt.append(unc_lt_item)
        
        
    # Compare to the naive method where you just use the index of the realtime
    # instead of its value - causes problems when there are missing records
    for i in range(int((len(rt_signals) - 1)/steplen)):
        #adjust slightly for the first one
        old_dt_percent.append(1 - ((lt_signals[(i+1)*steplen] - \
                                lt_signals[i*steplen]) / (rt_signals[(i+1) \
                                * steplen] - rt_signals[i*steplen])))




dt = np.array(dt_fraction)
np.save('deadtime_50s.npy', dt) # change this filename when you change the time
                                # period!


plt.plot(dt)

unc = np.array(unc_lt)
lt = np.array(lt_fraction)
print(unc/lt)
print("Generating plot...")
plt.show()
