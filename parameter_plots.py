# -*- coding: utf-8 -*-
"""
Created on Fri Nov 7 2025 10:00:00

@author: Isaac, Lauren

Plots area, sigma and mean of a Gaussian as well as time and deadtime

"""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from scipy.optimize import curve_fit
from scipy.integrate import quad


#this is our attempt to read the list file, see what's inside it.
# Opening the binary file in binary mode as rb(read binary)
def read_dataframe_file(filename, counts_per_kev):
    '''
    Reads a binary file and dataframes the resulting data

    Parameters
    ----------
    filename : str
        Name or directory of the file to be read

    counts_per_kev : float
        Calibration constant for the detector used

    Returns
    -------
    df : pandas DataFrame
        Dataframe of the data we're interested in
    '''

    f= open(filename, mode = "rb")

    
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

    return df


def fit_function(x, B, mu, sigma): #a Gaussian for fitting by Scipy
    return (B * np.exp(-1.0 * (x - mu)**2 / (2 * sigma**2)))

def gaussian_shape(df, counts_per_kev, steplen, peak, step_func):
    '''
    Sorts through data and determines properties of a Gaussian fit

    Parameters
    ----------
    df : pandas DataFrame
        All the data we need from the file
    
    counts_per_kev : float
        calibration constant

    steplen : int
        Determines how long we gather data for before fitting a curve to it (segment length)

    peak : float
        Estimated peak energy

    step_func : bool
        Determines if a step function should be used for background subtraction or not

    Returns
    -------
    plot_params : dict
        Parameters of the Gaussian to be plotted
    '''

    seg_choices = []
    int_areas = []
    sigmas = []
    centers = []

    segment_choice = 1

    for segment_choice in range(int(max(df['realtime'])/(steplen * 10000000))):


        bins = np.linspace(np.min(df['adc']), np.max(df['adc']), int((np.max(df['adc']) - np.min(df['adc'])) * counts_per_kev)) # setting up for our 0.2-wide bins
        binscenters = np.linspace(np.min(df['adc']) + 0.095, np.max(df['adc']) - 0.095, int((np.max(df['adc']) - np.min(df['adc'])) * counts_per_kev) - 1) #offset the first one just a little?


        xspace = np.linspace(min(bins), max(bins), len(bins) * 5) #for illustrating the Gaussian fit - not very important
        
        # time frame in s
        time_frame_start = steplen * segment_choice * 0.01
        time_frame_end = steplen * (segment_choice + 1) * 0.01


        # selects rows where df['realtime'] > 10,000,000 * steplen * segment_choice AND df['realtime'] < 10,000,000 * steplen * (segment_choice + 1)
        # this ensures we only use data from the timeframe we care about
        gauss_target = df.loc[(df['realtime'] > 10000000 * steplen * segment_choice) & (df['realtime'] < 10000000 * steplen * (segment_choice + 1))]


        #Now we make a histogram out of our data - faster computations!
        # data_entries_1 is an array of the values of the histogram
        # bins_1 is an array of the bin edges (left edges)
        data_entries_1, bins_1 = np.histogram(gauss_target['adc'], bins=bins)


        #Parameters for background estimation
        bg_width = 5
        bg_sigma = 1.0

        #Choosing a background section for subtraction. We choose the range between (center + estimated width) + 3 keV --> (center + estimated width * 3/2) + 3 keV
        bg_hi_df = gauss_target.loc[(gauss_target['adc'] > (peak + (bg_sigma * bg_width) + 3)) & (gauss_target['adc'] < (peak + (bg_sigma * bg_width * 1.5) + 3))]
        bg_hi = len(bg_hi_df)
        #Similar on the low side
        bg_lo_df = gauss_target.loc[(gauss_target['adc'] > (peak - (bg_sigma * bg_width * 1.5) - 3)) & (gauss_target['adc'] < (peak - (bg_sigma * bg_width) - 3))]
        bg_lo = len(bg_lo_df)

        if step_func:
            # Step function way   no of bins / (estimated width * calibration constant * 0.5)
            background_per_bin_hi = bg_hi / (bg_width * counts_per_kev * bg_sigma * 0.5)
            background_per_bin_lo = bg_lo / (bg_width * counts_per_kev * bg_sigma * 0.5)

            emin_raw = peak - 4

            # add a 0 to be removed later (makes num of data entries = num of bins)
            data_entries_1_plus_0 = list(data_entries_1)
            data_entries_1_plus_0.append(0)
            hist_data = {'data entries': data_entries_1_plus_0, 'bins': bins}
            hist_df = pd.DataFrame(hist_data)

            # separate bins below and above a certain energy
            data_entries_lo = hist_df.loc[hist_df['bins'] <= emin_raw]
            data_entries_hi_plus_0 = hist_df.loc[hist_df['bins'] > emin_raw]

            # *subtract* background from each of the histogram values
            bg_step_lo = data_entries_lo['data entries'] - background_per_bin_lo
            bg_step_hi_plus_0 = data_entries_hi_plus_0['data entries'] - background_per_bin_hi

            # get rid of 0
            bg_step_hi_plus_0_lst = list(bg_step_hi_plus_0)
            del bg_step_hi_plus_0_lst[-1]
            bg_step_hi = bg_step_hi_plus_0_lst

            # last bin before step
            step_end = data_entries_lo['bins'].max()
            bg_step = np.concatenate([np.array(bg_step_lo), np.array(bg_step_hi)])

            # fit the gaussian
            popt3, pcov3 = curve_fit(fit_function, xdata=binscenters, ydata=bg_step, p0 = [200000, peak, 0.3])

        else:
            # Average background way
            background_total = bg_hi + bg_lo
            background_per_bin = background_total / (bg_width * counts_per_kev * bg_sigma)
            
            # subtract the background from each of the histogram values and fit the gaussian
            no_background = data_entries_1 - background_per_bin
            popt3, pcov3 = curve_fit(fit_function, xdata=binscenters, ydata=no_background, p0 = [200000, peak, 0.3])


        sigma = abs(popt3[2])
        center = popt3[1]
        B_val = popt3[0]

        #setting up the correct range for integration and integrating to find area
        upper_bound = center + (sigma * 1.6449) + (3 * sigma)
        lower_bound = center - (sigma * 1.6449) - (3 * sigma)
        
        int_area = quad(fit_function, lower_bound, upper_bound, args=(B_val, center, sigma))
        #area = popt3[0] * np.sqrt(np.pi) * np.sqrt(2) * abs(popt3[2])

        # Add values we want to plot to lists
        seg_choices.append(segment_choice)
        sigmas.append(sigma)
        centers.append(center)
        int_areas.append(int_area[0])

        print(f'Loop {segment_choice} - Working...')

        plot_params = {"segments" : seg_choices, "sigmas" : sigmas, "means" : centers, "areas" : int_areas}

    return plot_params


def plot_vals(vals, steplen, peak, deadtime, figwidth, figheight): 
    '''
    Plots 10 graphs using five parameters of the data and fit

    Parameters
    ----------
    vals : dict
        Contains important values to be plotted (return from `gaussian_shape()`)
    steplen : int
        Segment length
    peak : float
        Estimated peak energy
    deadtime : file
        Contains the corresponding deadtime for our data (must have same steplen)
    figwidth : int or float
        Width of plot
    figheight : int or float
        height of plot
    '''
    
    if peak == 526: #and data is July 3 first 3 hrs
        vals["areas"][185] = (vals["areas"][184] + vals["areas"][186]) / 2
        print("Segment 185 area has been replaced with a value halfway between those of segments 184 and 186  (unreliable data point)")
    
    deadtime_frac = np.load(deadtime)
    segments = np.array(vals["segments"])
    stdevs = np.array(vals["sigmas"])
    means = np.array(vals["means"])
    areas = np.array(vals["areas"])

    # Graphs

    # Create a figure and a 2x5 grid of subplots
    fig, axes = plt.subplots(2, 5, figsize=(figwidth, figheight), layout = "constrained")

    # Area vs time
    axes[0, 0].plot(segments, areas, color = "blue")
    axes[0, 0].set_title("Area vs time")
    axes[0, 0].set_ylabel("Area")
    axes[0, 0].set_xlabel(f"Segment ({steplen * 0.01:.0f}s intervals)")

    # Sigma vs time
    axes[0, 1].plot(segments, stdevs, color = "red")
    axes[0, 1].set_title("Sigma vs time")
    axes[0, 1].set_ylabel("Sigma")
    axes[0, 1].set_xlabel(f"Segment ({steplen * 0.01:.0f}s intervals)")

    # <E> vs time
    axes[1, 0].plot(segments, means, color = "green")
    axes[1, 0].set_title("Peak center energy vs time")
    axes[1, 0].set_ylabel("Peak center energy (keV)")
    axes[1, 0].set_xlabel(f"Segment ({steplen * 0.01:.0f}s intervals)")

    # deadtime vs time
    axes[1, 1].plot(segments, deadtime_frac, color = "darkcyan")
    axes[1, 1].set_title("Deadtime vs time")
    axes[1, 1].set_xlabel(f"Segment ({steplen * 0.01:.0f}s intervals)")
    axes[1, 1].set_ylabel("Deadtime (fraction)")

    # Area vs <E>
    axes[0, 2].scatter(means, areas, color = "black")
    axes[0, 2].set_title("Area vs peak center energy")
    axes[0, 2].set_ylabel("Area")
    axes[0, 2].set_xlabel("Peak center energy (keV)")

    # Area vs sigma
    axes[1, 2].scatter(stdevs, areas, color = "orange")
    axes[1, 2].set_title("Area vs sigma")
    axes[1, 2].set_ylabel("Area")
    axes[1, 2].set_xlabel("Sigma")

    # Sigma vs <E>
    axes[0, 3].scatter(means, stdevs, color = "purple")
    axes[0, 3].set_title("Sigma vs peak center energy")
    axes[0, 3].set_ylabel("Sigma")
    axes[0, 3].set_xlabel("Peak center energy (keV)")

    # <E> vs deadtime
    axes[1, 3].scatter(deadtime_frac, means, color = "olive")
    axes[1, 3].set_title("Peak center energy vs deadtime")
    axes[1, 3].set_ylabel("Peak center energy")
    axes[1, 3].set_xlabel("Deadtime (fraction)")

    # area vs deadtime
    axes[0, 4].scatter(deadtime_frac, areas, color = "cyan")
    axes[0, 4].set_title("Area vs deadtime")
    axes[0, 4].set_ylabel("Area")
    axes[0, 4].set_xlabel("Deadtime (fraction)")

    # sigma vs deadtime
    axes[1, 4].scatter(deadtime_frac, stdevs, color = "magenta")
    axes[1, 4].set_title("Sigma vs deadtime")
    axes[1, 4].set_ylabel("Sigma")
    axes[1, 4].set_xlabel("Deadtime (fraction)")

    # Figure title
    fig.suptitle(f'Xe-135m First 3 Hours July 3 {peak} peak', fontsize=16)

    # Save to desired folder and show
    #plt.savefig(r'C:\Users\lozin\OneDrive - The University of Texas at Austin\NETL Xe 135m\Data\figures and animations\Xe-135m 0-3 hours July 3 250 keV parameter plots.png')
    plt.show()


def main():
    filename = r"C:\Users\lozin\OneDrive - The University of Texas at Austin\NETL Xe 135m\Data\July 3\135m_3hr.Lis"
    counts_per_kev = 5.347
    steplen = 5000 # multiply by 10ms to see stepsize. 100 = 1 second, 10000 = 100 seconds
    peak = 250#778.9 # peak to focus on
    step_func = True
    figw = 16
    figh = 8
    deadtime = r'C:\Users\lozin\OneDrive - The University of Texas at Austin\NETL Xe 135m\Code\numpy files deadtime\deadtime_50s_5.07_Xe135m_july3_3hr_TEST.npy'
    df = read_dataframe_file(filename, counts_per_kev)
    vals = gaussian_shape(df, counts_per_kev, steplen, peak, step_func)
    plot_vals(vals, steplen, peak, deadtime, figw, figh)
    print("End")

if __name__ == '__main__':
    main()