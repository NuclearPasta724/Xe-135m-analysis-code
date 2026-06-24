# -*- coding: utf-8 -*-
"""
Created on Sun Mar  3 15:44:10 2024

@author: Isaac
"""
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np




#this is our attempt to read the list file, see what's inside it.

 
# Opening the binary file in binary mode as rb(read binary)
#f = open("Eu152.Lis", mode="rb")
#f= open("SDS50-21224178-201.Lis", mode = "rb")
f= open("135m_3hr.Lis", mode = "rb")
#f= open("Overnight Count 2D stand tPNT list.Lis", mode = "rb")

#SDS50-21224178-201
#40min-89m-postexposure
 
# Reading file data with read() method
header = f.read(256)


# Knowing the Type of our data
#print(type(header))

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

#print(str(address))


vals = []
realtimes = []
livetimes = []
deadtime_percent = []
rt_val = 0
lt_val = 0

rt_signals = []
lt_signals = []

counts_per_kev = 5.07

a = 0.057905366
b = 0.158825545
c = 3.552063388



def calculate_efficiency(energy):
    return np.exp(-((np.log(energy)**2)*a+(np.log(energy)*b)+c))

eff_393 = calculate_efficiency(393)
eff_909 = calculate_efficiency(909)
eff_587 = calculate_efficiency(587)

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
print("File has been read")

data = {'realtime': realtimes, 'livetime': livetimes, 'adc': vals}
df = pd.DataFrame(data)
print("File has been dataframed")

steplen = 20000 # multiply by 10ms to get the deadtime step things; this is once per second.

#Calculate deadtime
old_dt_percent = []
dt_fraction = []
lt_fraction = []
unc_lt = []
for i in range(int(max(rt_signals)/steplen)): #now we have a constant dt! yay!
    idx = np.searchsorted(rt_signals, (i * steplen)) #find the value closest to the right one
    #use it to compute actual time!
    val = (1 - ((lt_signals[idx + steplen] - lt_signals[idx])/(rt_signals[idx + steplen] - rt_signals[idx])))
    dt_fraction.append(val)
    val = ((lt_signals[idx + steplen] - lt_signals[idx])/(rt_signals[idx + steplen] - rt_signals[idx])) # this is fraction of livetime per deadtime
    lt_fraction.append(val)
    unc_lt.append(val * (np.sqrt((11/(rt_signals[idx + steplen] - rt_signals[idx]))**2 + (1 / ((lt_signals[idx + steplen] - lt_signals[idx])))**2)))
    
for i in range(int((len(rt_signals) - 1)/steplen)):
    #adjust slightly for the first one
    old_dt_percent.append(1 - ((lt_signals[(i+1)*steplen] - lt_signals[i*steplen])/(rt_signals[(i+1)*steplen] - rt_signals[i*steplen])))


"""
#improved signal grabs
signal_393 = df.loc[(df['adc'] > 390) & (df['adc'] < 395)]
bg_393 = df.loc[(df['adc'] > 395) & (df['adc'] < 400)]

signal_587 = df.loc[(df['adc'] > 585) & (df['adc'] < 591)]
bg_587= df.loc[(df['adc'] > 591) & (df['adc'] < 597)]

signal_909 = df.loc[(df['adc'] > 907) & (df['adc'] < 913)]
bg_909 = df.loc[(df['adc'] > 901) & (df['adc'] < 907)]



#use steplen again


total_rate = []
rate_587 = []
bgrate_587 = []
    
for i in range (int(max(df['realtime'])/(steplen * 10000000))): # go thru all of time, once per (steplen * 0.01 seconds)
    total_rate.append(len(df[(df['realtime'] > 10000000*steplen*i) & (df['realtime'] < 10000000*steplen*(i+1))]))
    rate_587.append(len(signal_587[(signal_587['realtime'] > 10000000*steplen*i) & (signal_587['realtime'] < 10000000*steplen*(i+1))]))
    bgrate_587.append(len(bg_587[(bg_587['realtime'] > 10000000*steplen*i) & (bg_587['realtime'] < 10000000*steplen*(i+1))]))



live_rate = []
for i in range(len(total_rate)):
    live_rate.append(total_rate[i] / (1 - dt_fraction[i]))

bad_live_rate = []
for i in range(len(old_dt_percent)):
    bad_live_rate.append(total_rate[i] / (1 - old_dt_percent[i]))


live_393 = []
live_909 = []
live_587= []


for i in range(len(rate_587)):
    live_587.append(rate_587[i] - bgrate_587[i])


final_393 = []
final_909 = []
final_587 = []
ugly_587 = []

for i in range(len(live_587)):
    final_587.append(live_587[i] / lt_fraction[i] / eff_587)
    ugly_587.append(live_587[i] / (1 - old_dt_percent[i]) / eff_587)



fig, ax1 = plt.subplots()
ax1.plot(old_dt_percent, color = 'red', label = 'naive deadtime')
ax1.plot(dt_fraction, color = 'green', label = 'corrected deadtime')
ax2 = ax1.twinx()
ax2.plot(total_rate, color = 'blue', label = 'total count rate')
ax2.plot(live_rate, color = 'orange', label = 'count rate - adjusted for deadtime')
ax2.plot(bad_live_rate, color = 'purple', label = 'count rate - incorrect deadtime')
fig.legend()

"""

#plt.plot(old_dt_percent, label = "normal way")
#plt.plot(dt_fraction, label = "fancy way")

dt = np.array(dt_fraction)
np.save('deadtime_200s.npy', dt)

plt.plot(dt)

unc = np.array(unc_lt)
lt = np.array(lt_fraction)
print(unc/lt)