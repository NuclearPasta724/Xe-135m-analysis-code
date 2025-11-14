# -*- coding: utf-8 -*-
"""
Created on Sun Mar  3 15:44:10 2024

@author: Isaac
"""
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np



 
# Opening the binary file in binary mode as rb(read binary)
#f= open("135m_3hr.Lis", mode = "rb")
#f = open("135m_3hrto8hr.Lis", mode = 'rb')
#f = open("135m_8hrto25hr.Lis", mode = 'rb')
#f = open("135m_25hrTo90hr.Lis", mode = 'rb')
#f = open("135m_90hrTo121hr.Lis", mode = 'rb')


f = open("Eu152-1hr-Nshutoff-openedClamShell.Lis", mode = 'rb') #This is from clamshell at high count rate, pretty significant deadtime.

#f = open("650seconds_50kW_10s.Lis", mode = 'rb') #this is from NAA station


# Reading file data with read() method
header = f.read(256)


#Debugging data from list file
headerformat = header[0:4]
listdatastyle = header[4:8]
styleID = int(listdatastyle[0])


starttime = header[8:16]
address = header[16:96]
mcb_style = header[96:105]

energy_unit = header[202:206]



vals = [] 
realtimes = [] #stores realtime corresponding to ADC word
livetimes = [] #stores livetime corresponding to ADC word


rt_val = 0
lt_val = 0

rt_signals = []
lt_signals = []




if (styleID == 2): #we're in PRO list format - this is what we expect


    data = f.read(4)
    while data:
        data_int = data[0] + (data[1] * 256) + (data[2] * 256 * 256) + (data[3] * 256 * 256 * 256)
        
        #based on the first 2 bits, we decide the type.
        word_type = (data_int & 0xC0000000) >> 30
        
        
        if word_type == 3: #ADC word
            adc_val = (data_int & 0x3FFF0000) >> 16 #take the upper bits
            vals.append(adc_val)
            adc_time = (data_int & 0xFFFF) * 200 #this is in ns
            real_time = adc_time + (rt_val * 1E7)#also in ns
            realtimes.append(real_time)
            live_time = adc_time + (lt_val * 1E7)
            livetimes.append(live_time)
            
        elif word_type == 2: # RT word
            rt_val = (data_int & 0x3FFFFFFF) #time in 10ms ticks
            rt_signals.append(rt_val)
            
        elif word_type == 1: # LT word
            lt_val = (data_int & 0x3FFFFFFF) #time in 10ms ticks
            lt_signals.append(lt_val)
        
        data = f.read(4)
# Closing the opened file
f.close()


frac_missing = (rt_signals[len(rt_signals) - 1] - len(rt_signals))/rt_signals[len(rt_signals) - 1]



print("Number of RT words: " + str(len(rt_signals)))
print("Number of LT words: " + str(len(lt_signals)))

print("Expected number of RT words: " + str(rt_signals[len(rt_signals) - 1] - rt_signals[0]))
