"""
File: manual_fit_with_step.py
Author: Lauren

Collects data for half-life computation and generates an animation
"""
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
import sys
import matplotlib.animation as animation


# Opening the binary file in binary mode as rb(read binary)

#f = open("135m_3hr.Lis", mode = "rb")
#f = open("135m_3hrto8hr.Lis", mode = 'rb')
f = open(r"C:\Users\lozin\OneDrive - The University of Texas at Austin\NETL Xe 135m\Data\July 3\135m_3hr.Lis", mode = 'rb')
 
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

counts_per_kev = 5.347 #ClamShell exp 2 #5.07 <- ClamShell experiment # 7.24 <- NAA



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

steplen = 5000 # multiply by 10ms to see stepsize.
#100 = 1 second, 10000 = 100 seconds


deadtime_fraction = np.load(r'C:\Users\lozin\OneDrive - The University of Texas at Austin\NETL Xe 135m\Code\numpy files deadtime\deadtime_50s_July_3_3hr.npy') #the 10s is nice too.

lt_fraction = 1 - deadtime_fraction

#with np.printoptions(threshold=sys.maxsize):
#    print(deadtime_fraction)
#    print()
#    print(lt_fraction)


step_func = True

unc_superrawfit = []

superraw_subtracted = []

unc_superraw_subtracted = []

if step_func:
    superrawbg_hi = []
    superrawbg_lo = []
    superrawfit_hi = []
    superrawfit_lo = []
else:
    superrawfit = [] #this'll be the counts in the RoI
    superrawbg = [] #counts in a particular area around the RoI (background estimation)

peak = 249.6 #Xe135 - 249.6/526.6/608.2
superrawtop = peak + 5 #5 keV on each side of centroid
superrawbot = peak - 5 

rawbghitop = superrawtop + 5  #then we push the background bins 5 keV away.
rawbghibot = rawbghitop + 3
rawbglotop = superrawbot - 5
rawbglobot = rawbglotop - 3


bin_mult = counts_per_kev #more or less bins per kev - we have ADC increments of 0.2 kev-ish.


bins = np.linspace(np.min(vals), np.max(vals), int((np.max(vals) - np.min(vals)) * counts_per_kev)) # setting up for our 0.2-wide bins
binscenters = np.linspace(np.min(vals) + 0.095, np.max(vals) - 0.095, int((np.max(vals) - np.min(vals)) * counts_per_kev) - 1) #offset the first one just a little?


xspace = np.linspace(min(bins), max(bins), len(bins) * 5) #for illustrating the Gaussian fit - not very important

def gaussian_function(x, B, mu, sigma): #a Gaussian for fitting by Scipy
    return (B * np.exp(-1.0 * (x - mu)**2 / (2 * sigma**2)))


def calculation(segment_choice):

    
    gauss_target = df.loc[(df['realtime'] > 10000000 * steplen * segment_choice) & (df['realtime'] < 10000000 * steplen * (segment_choice + 1))] # ensures we are only looking at data from one particular timeframe

    #Choosing a background section for subtraction. We choose the range between the bottom and top of the sideband
    bg_hi_df = gauss_target.loc[(gauss_target['adc'] > rawbghitop) & (gauss_target['adc'] < rawbghibot)]
    bg_hi = len(bg_hi_df) # counts in hi sideband
    #Similar for the low sideband
    bg_lo_df = gauss_target.loc[(gauss_target['adc'] > rawbglobot) & (gauss_target['adc'] < rawbglotop)]
    bg_lo = len(bg_lo_df)
    
    #Now we make a histogram out of our data - faster computations!
    data_entries_1, bins_1 = np.histogram(gauss_target['adc'], bins=bins)


    if step_func:

        # determine energy at which we change from using the lo sideband background to the hi sideband background
        emin_raw = peak - 4 # fixed point for consistency

        # add a 0 to be removed later (makes num of data entries = num of bins)
        data_entries_1_plus_0 = list(data_entries_1)
        data_entries_1_plus_0.append(0)
        hist_data = {'data entries': data_entries_1_plus_0, 'bins': bins}
        hist_df = pd.DataFrame(hist_data)

        # separate bins below and above a certain energy
        data_entries_lo = hist_df.loc[hist_df['bins'] <= emin_raw]
        data_entries_hi_plus_0 = hist_df.loc[hist_df['bins'] > emin_raw]


        # determine number of counts in roi on hi step side and on lo step side
        num_bins_superraw_above_e = 0 #measure width of our RoI
        add_hi = 0
        num_bins_superraw_below_e = 0
        add_lo = 0

        roi_idx = hist_df.loc[(hist_df['bins'] > superrawbot) & (hist_df['bins'] < superrawtop)].index # row indices of all rows in RoI
        for i in range(len(hist_df.loc[(hist_df['bins'] > superrawbot) & (hist_df['bins'] < superrawtop)])):
            bin_e = hist_df.iloc[roi_idx[i], 1]
            if bin_e <= emin_raw:
                add_lo += hist_df.iloc[roi_idx[i], 0] #add up all the columns below step energy
                num_bins_superraw_below_e += 1
            else:
                add_hi += hist_df.iloc[roi_idx[i], 0] #add up all the columns above step energy
                num_bins_superraw_above_e += 1
        

        # counts in the hi sideband and counts in the lo sideband
        num_bins_rawbg_hi = 0
        num_bins_rawbg_lo = 0
        add_hi_sideband = 0
        add_lo_sideband = 0

        #adding up counts in the hi sideband
        roi_idx = hist_df.loc[(hist_df['bins'] > rawbghitop) & (hist_df['bins'] < rawbghibot)].index # indices of all rows in hi sideband
        
        for i in range(len(hist_df.loc[(hist_df['bins'] > rawbghitop) & (hist_df['bins'] < rawbghibot)])): 
            add_hi_sideband += hist_df.iloc[roi_idx[i], 0]
            num_bins_rawbg_hi += 1
        
        #adding up counts in the lo sideband
        roi_idx = hist_df.loc[(hist_df['bins'] > rawbglobot) & (hist_df['bins'] < rawbglotop)].index # indices of all rows in lo sideband

        for i in range(len(hist_df.loc[(hist_df['bins'] > rawbglobot) & (hist_df['bins'] < rawbglotop)])): 
            add_lo_sideband += hist_df.iloc[roi_idx[i], 0]
            num_bins_rawbg_lo += 1
        

        # bg per bin =          no of counts / no of bins
        background_per_bin_hi = bg_hi / num_bins_rawbg_hi
        background_per_bin_lo = bg_lo / num_bins_rawbg_lo

        # *subtract* background from each of the histogram values
        bg_step_lo = data_entries_lo['data entries'] - background_per_bin_lo
        bg_step_hi_plus_0 = data_entries_hi_plus_0['data entries'] - background_per_bin_hi

        # get rid of 0 from earlier
        bg_step_hi_plus_0_lst = list(bg_step_hi_plus_0)
        del bg_step_hi_plus_0_lst[-1]
        bg_step_hi = bg_step_hi_plus_0_lst

        # determine last bin before step
        step_end = data_entries_lo['bins'].max()
        bg_step = np.concatenate([np.array(bg_step_lo), np.array(bg_step_hi)])
        
        # with np.printoptions(threshold=sys.maxsize):
        #     print(f"data_entries_1: {data_entries_1}")
        #     print(f"bg_step: {bg_step}")
        #     print(bg_step)

        hist_nobg = data_entries_1 - bg_step

        # fit gaussian (for plotting later)
        popt3, pcov3 = curve_fit(gaussian_function, xdata=binscenters, ydata=hist_nobg, p0 = [200000, peak, 0.3])

        return_dict = {"gauss" : popt3, "hist" : data_entries_1, "bg_step" : bg_step, "hist_bgsub" : hist_nobg, "step_change" : step_end, "bg_per_bin_lo" : background_per_bin_lo, "bg_per_bin_hi" : background_per_bin_hi, "roi_count_hi" : add_hi, "roi_count_lo" : add_lo, "count_hi_sideband" : add_hi_sideband, "count_lo_sideband" : add_lo_sideband, "bins_above_e" : num_bins_superraw_above_e, "bins_below_e" : num_bins_superraw_below_e, "bins_bg_hi" : num_bins_rawbg_hi, "bins_bg_lo" : num_bins_rawbg_lo}

    else:
        # add a zero and dataframe (0 doesn't matter because it gets added at the end which is a way higher energy than we would look at - could there be a better way?)
        data_entries_1_plus_0 = list(data_entries_1)
        data_entries_1_plus_0.append(0)
        hist_data = {'data entries': data_entries_1_plus_0, 'bins': bins}
        hist_df = pd.DataFrame(hist_data)

        num_bins_superraw = 0 #measure width of our RoI
        add = 0
        roi_idx = hist_df.loc[(hist_df['bins'] > superrawbot) & (hist_df['bins'] < superrawtop)].index

        for i in range(len(hist_df.loc[(hist_df['bins'] > superrawbot) & (hist_df['bins'] < superrawtop)])):
            add += hist_df.iloc[roi_idx[i], 0] #add up all the counts in the RoI
            num_bins_superraw += 1
        
        # sideband data
        num_bins_rawbg = 0
        add_sidebands = 0

        # hi sideband
        roi_idx = hist_df.loc[(hist_df['bins'] > rawbghitop) & (hist_df['bins'] < rawbghibot)].index
        for i in range(len(hist_df.loc[(hist_df['bins'] > rawbghitop) & (hist_df['bins'] < rawbghibot)])): 
            add_sidebands += hist_df.iloc[roi_idx[i], 0] #adding up counts in the hi sideband
            num_bins_rawbg += 1

        # lo sideband
        roi_idx = hist_df.loc[(hist_df['bins'] > rawbglobot) & (hist_df['bins'] < rawbglotop)].index
        for i in range(len(hist_df.loc[(hist_df['bins'] > rawbglobot) & (hist_df['bins'] < rawbglotop)])): 
            add_sidebands += hist_df.iloc[roi_idx[i], 0] #adding counts in the lo sideband to counts in the hi sideband
            num_bins_rawbg += 1
        
        background_total = bg_hi + bg_lo
        # bg per bin =       no of counts / no of bins
        background_per_bin = background_total / num_bins_rawbg
        no_background = data_entries_1 - background_per_bin

        # fit gaussian (for plotting later)
        popt3, pcov3 = curve_fit(gaussian_function, xdata=binscenters, ydata=no_background, p0 = [200000, peak, 0.3])

        return_dict = {"gauss" : popt3, "hist" : data_entries_1, "hist_bgsub" : no_background, "bg_per_bin" : background_per_bin, "roi_count" : add, "sideband_count" : add_sidebands, "roi_bins" : num_bins_superraw, "sideband_bins" : num_bins_rawbg}

    return return_dict

# do calculations for all segments and stick dictionaries into a list
results = []
for segment_choice in range (int(max(df['realtime'])/(steplen * 10000000))):
    results.append(calculation(segment_choice))


if step_func:
    # sort all the values from each dictionary into arrays
    superrawfit_hi = np.array([r["roi_count_hi"] for r in results])
    superrawfit_lo = np.array([r["roi_count_lo"] for r in results])
    add_hi_sideband = np.array([r["count_hi_sideband"] for r in results])
    add_lo_sideband = np.array([r["count_lo_sideband"] for r in results])
    num_bins_superraw_above_e = np.array([r["bins_above_e"] for r in results])
    num_bins_superraw_below_e = np.array([r["bins_below_e"] for r in results])
    num_bins_rawbg_hi = np.array([r["bins_bg_hi"] for r in results])
    num_bins_rawbg_lo = np.array([r["bins_bg_lo"] for r in results])
    bg_step = np.array([r["bg_step"] for r in results])
    step_end = np.array([r["step_change"] for r in results])
    bg_per_bin_lo = np.array([r["bg_per_bin_lo"] for r in results])
    bg_per_bin_hi = np.array([r["bg_per_bin_hi"] for r in results])
    hists = np.stack([r["hist"] for r in results])
    hists_bgsub = np.stack([r["hist_bgsub"] for r in results])
    fits = np.stack([r["gauss"] for r in results])

    for segment_choice in range (int(max(df['realtime'])/(steplen * 10000000))):
        # background 
        #(total no of counts in hi sideband * total no of bins in hi part of roi) / num of bins in hi sideband
        superrawbg_hi.append(add_hi_sideband[segment_choice] * num_bins_superraw_above_e[segment_choice]/num_bins_rawbg_hi[segment_choice]) #correct for when we have a wider or narrower background section
        np.array(superrawbg_hi)
        #(total no of counts in lo sideband * total no of bins in lo part of roi) / num of bins in lo sideband
        superrawbg_lo.append(add_lo_sideband[segment_choice] * num_bins_superraw_below_e[segment_choice]/num_bins_rawbg_lo[segment_choice]) #correct for when we have a wider or narrower background section
        np.array(superrawbg_lo)
        
        # total no of counts in roi - background 
        superraw_subtracted.append((superrawfit_lo[segment_choice] - superrawbg_lo[segment_choice]) + (superrawfit_hi[segment_choice] - superrawbg_hi[segment_choice]))
        np.array(superraw_subtracted)

        # uncertainty of no of counts in roi
        unc_superrawfit.append(np.sqrt(superrawfit_hi[segment_choice] + superrawfit_lo[segment_choice]))
        np.array(unc_superrawfit)

        # uncertainty of bg subbed
        # unc of roi counts + (background * (1 + (no of bins in peak/no of bins in sidebands)))
        var_signal = (superrawfit_lo[segment_choice] + superrawfit_hi[segment_choice] + superrawbg_lo[segment_choice] * (num_bins_superraw_below_e[segment_choice] / num_bins_rawbg_lo[segment_choice]) + superrawbg_hi[segment_choice] * (num_bins_superraw_above_e[segment_choice] / num_bins_rawbg_hi[segment_choice]))
        unc_superraw_subtracted.append(np.sqrt(var_signal))
        np.array(unc_superraw_subtracted)

else:
    # sort all the values from each dictionary into arrays
    superrawfit = np.array([r["roi_count"] for r in results])
    add_sidebands = np.array([r["sideband_count"] for r in results])
    num_bins_superraw = np.array([r["roi_bins"] for r in results])
    num_bins_rawbg = np.array([r["sideband_bins"] for r in results])
    bg_per_bin = np.array([r["bg_per_bin"] for r in results])
    hists = np.stack([r["hist"] for r in results])
    hists_bgsub = np.stack([r["hist_bgsub"] for r in results])
    fits = np.stack([r["gauss"] for r in results]) 
   
    for segment_choice in range (int(max(df['realtime'])/(steplen * 10000000))):
        # avg background
        #(total no of counts in sidebands * total no of bins in roi) / num of bins in sidebands
        superrawbg.append(add_sidebands[segment_choice] * num_bins_superraw[segment_choice]/num_bins_rawbg[segment_choice]) #correct for when we have a wider or narrower background section
        np.array(superrawbg)

        # total no of counts in roi - background
        superraw_subtracted.append(superrawfit[segment_choice] - superrawbg[segment_choice])
        np.array(superraw_subtracted)

        # uncertainty of no of counts in roi
        unc_superrawfit.append(np.sqrt(superrawfit[segment_choice]))
        np.array(unc_superrawfit)

        # uncertainty of bg subbed
        unc_superraw_subtracted.append(np.sqrt(superrawfit[segment_choice] + superrawbg[segment_choice]*(1 + (num_bins_superraw[segment_choice]/num_bins_rawbg[segment_choice]))))
        np.array(unc_superraw_subtracted)

# need to see what's going on here...
if peak == 526.6:
    # get rid of last two
    superraw_subtracted_new = superraw_subtracted[:-2]
    unc_superraw_subtracted_new = unc_superraw_subtracted[:-2]
elif step_func:
    superraw_subtracted_new = superraw_subtracted[:-2]
    unc_superraw_subtracted_new = unc_superraw_subtracted[:-2]
else:
    superraw_subtracted_new = superraw_subtracted
    unc_superraw_subtracted_new = unc_superraw_subtracted

print(f"superraw_subtracted: \n{superraw_subtracted}")

# divide by livetime to get activity
if step_func:
    measured_activity = superraw_subtracted_new / lt_fraction
else:
    measured_activity = superraw_subtracted / lt_fraction

sigma_activity = unc_superraw_subtracted_new / lt_fraction
print(measured_activity)
print(sigma_activity)

# saves data first, then runs animation
#np.save(r'C:\Users\lozin\OneDrive - The University of Texas at Austin\NETL Xe 135m\half-life fitting\526.6kev_Xe_trial_5.347_july3_3hr_ClamShell_sigma.npy', sigma_activity)
#np.save(r'C:\Users\lozin\OneDrive - The University of Texas at Austin\NETL Xe 135m\half-life fitting\526.6kev_Xe_trial_5.347_july3_3hr_ClamShell.npy', measured_activity)
#print("Activity and uncertainty saved")


# plotting and animating
# want to plot: histogram, histogram bg subbed, bg subbed function, deadtime/livetime, sideband lines

#plot initial lines and histograms
fig, ax = plt.subplots(figsize=(16, 8))


B_val, mean, stdev = fits[0]
hist_bars_bg = hists[0]

bar_bg = ax.bar(binscenters, hist_bars_bg, width=bins[1] - bins[0], color='orange', label = "With background")

gaussian, = ax.plot(xspace, gaussian_function(xspace, B_val, mean, stdev) + 0.1, label = "Gaussian + 0.1")

bg_lo_bot_line = ax.axvline(rawbglobot, color="green", linestyle="--", label="Side bands")
bg_lo_top_line = ax.axvline(rawbglotop, color="green", linestyle="--")
bg_hi_bot_line = ax.axvline(rawbghibot, color="green", linestyle="--")
bg_hi_top_line = ax.axvline(rawbghitop, color="green", linestyle="--")
roi_bot_line = ax.axvline(superrawbot, color="black", linestyle="--", label="RoI")
roi_top_line = ax.axvline(superrawtop, color="black", linestyle="--")

if step_func:
    seg_bg_step = bg_step[segment_choice]
    seg_step_end = step_end[segment_choice]
    seg_bg_per_bin_lo = bg_per_bin_lo[segment_choice]
    seg_bg_per_bin_hi = bg_per_bin_hi[segment_choice]
    bar_no_bg = ax.bar(binscenters, seg_bg_step, width=bins[1] - bins[0], color='navy', label = "Background subtracted - step function")
    bg_sub_line_hi, = ax.plot([seg_step_end + 0.095, 5000], [seg_bg_per_bin_hi, seg_bg_per_bin_hi], color="red", linestyle="--", label=f"Background level >{seg_step_end + 0.095:.4f}: {seg_bg_per_bin_hi:.4f}") # +0.095 shifts line to end at bincenter
    bg_sub_line_lo, = ax.plot([0, seg_step_end + 0.095], [seg_bg_per_bin_lo, seg_bg_per_bin_lo], color="cyan", linestyle="--", label=f"Background level <={seg_step_end + 0.095:.4f}: {seg_bg_per_bin_lo:.4f}")
    step_line, = ax.plot([seg_step_end + 0.095, seg_step_end + 0.095], [seg_bg_per_bin_lo, seg_bg_per_bin_hi], color="yellow", linestyle="--")
else:
    seg_bg_per_bin = bg_per_bin[segment_choice]
    no_background = hist_bars_bg - seg_bg_per_bin
    bar_no_bg = ax.bar(binscenters, no_background, width=bins[1] - bins[0], color='navy', label = "Background subtracted")
    bg_sub_line = ax.axhline(seg_bg_per_bin, color="red", linestyle="--", label=f"Background level: {seg_bg_per_bin:.4f}")

def animate(segment_choice):

    B_val, mean, sigma = fits[segment_choice]
    stdev = abs(sigma)

    for rect, new_height in zip(bar_bg, hists[segment_choice]):
        rect.set_height(new_height)
    
    gaussian.set_ydata(gaussian_function(xspace, B_val, mean, stdev) + 0.1)

    if step_func:
        seg_bg_step = bg_step[segment_choice]
        seg_step_end = step_end[segment_choice]
        seg_bg_per_bin_lo = bg_per_bin_lo[segment_choice]
        seg_bg_per_bin_hi = bg_per_bin_hi[segment_choice]
        # update bg subbed histogram bar heights
        for rect, new_height in zip(bar_no_bg, seg_bg_step):
            rect.set_height(new_height)
        # update lower-energy background level
        bg_sub_line_lo.set_xdata([0, seg_step_end + 0.095])
        bg_sub_line_lo.set_ydata([seg_bg_per_bin_lo, seg_bg_per_bin_lo])
        bg_sub_line_lo.set_label(f"Background level <={seg_step_end + 0.095:.2f}: {seg_bg_per_bin_lo:.4f}")
        # update higher-energy background level
        bg_sub_line_hi.set_xdata([seg_step_end + 0.095, 5000])
        bg_sub_line_hi.set_ydata([seg_bg_per_bin_hi, seg_bg_per_bin_hi])
        bg_sub_line_hi.set_label(f"Background level >{seg_step_end + 0.095:.2f}: {seg_bg_per_bin_hi:.4f}")
        # update vertical step line
        step_line.set_xdata([seg_step_end + 0.095, seg_step_end + 0.095])
        step_line.set_ydata([seg_bg_per_bin_lo, seg_bg_per_bin_hi])
    else:
        seg_bg_per_bin = bg_per_bin[segment_choice]
        no_background = hists[segment_choice] - seg_bg_per_bin
        # update the histogram with background subtracted and the average background level
        for rect, new_height in zip(bar_no_bg, no_background):
            rect.set_height(new_height)
        bg_sub_line.set_ydata([seg_bg_per_bin])
        bg_sub_line.set_label(f"Background level: {seg_bg_per_bin:.4f}")

    # update the legend
    ax.legend(loc="upper right", title = f"Segment {segment_choice}\nSegment length: {steplen / 100:.0f}s")

# 2000 ms between frames, 10000 ms between cycles
ani = animation.FuncAnimation(fig, animate, frames=range(int(max(df['realtime'])/(steplen * 10000000))), interval=2000, blit=False, repeat_delay=10000)
    

plt.xlim(235, 265) #remember to change when changing peak (caught me out a few times)
plt.yscale("log")
plt.ylim(0.07, 2100)
plt.xlabel("Energy (keV)")
plt.title(f"Gaussian shape over time (Xe-135m July 3 {peak} peak step function)")
plt.legend(loc="upper right")

plt.show()


print("End")
    
#The ones we need for a half-life fit are:
#superraw_subtracted / lt_fraction
#unc_superraw_subtracted / lt_fraction
#Here we could also do some computation of the uncertainty, using Gilmore formulas. All the necessary information is here.

