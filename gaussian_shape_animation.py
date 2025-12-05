'''
Created on Tue Nov 11 2025 23:00:00

Authors: Lauren, Isaac

TODO:
- create program showing/using fixed sidebars and one showing/using dynamic sidebars

'''

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import matplotlib.animation as animation

from scipy.optimize import curve_fit


def read_dataframe_file(filename, counts_per_kev):
    '''
    Reads a binary file and dataframes the resulting data

    Parameters
    ----------
    filename : str
        Name or directory of the file to be read

    counts_per_kev : float
        Calibration constant for the detector used
    '''

    # Opening the binary file in binary mode as rb(read binary)
    f= open(filename, mode = "rb")


    # Reading file data with read() method
    header = f.read(256)

    listdatastyle = header[4:8]
    styleID = int(listdatastyle[0])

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
                vals.append(adc_val/counts_per_kev)# converts to energy before appending
                adc_time = (data_int & 0xFFFF) * 200 #this is in ns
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

def find_graph_vals(segment_choice, df, steplen, counts_per_kev, peak, step_func):
    '''
    Finds all values necessary for graphing histograms, lines, and gaussian
    
    Parameters
    ----------
    segment_choice : int
        Determines which segment of the whole dataset will be analyzed

    df : DataFrame
        Contains entire dataset
    
    steplen : int
        Length of a segment

    counts_per_kev : float
        Calibration constant for the detector used

    peak : float
        Expected peak energy in keV

    step_func : bool
        Determines whether a step function is used to calculate background energy level
    '''
    
    bins = np.linspace(np.min(df['adc']), np.max(df['adc']), int((np.max(df['adc']) - np.min(df['adc'])) * counts_per_kev)) # setting up for our 0.2-wide bins
    binscenters = np.linspace(np.min(df['adc']) + 0.095, np.max(df['adc']) - 0.095, int((np.max(df['adc']) - np.min(df['adc'])) * counts_per_kev) - 1) #offset the first one just a little?

    xspace = np.linspace(min(bins), max(bins), len(bins) * 5) #for illustrating the Gaussian fit - not very important

    # time frame in s
    #time_frame_start = steplen * segment_choice * 0.01
    #time_frame_end = steplen * (segment_choice + 1) * 0.01


    # selects rows where df['realtime'] > 10,000,000 * steplen * segment_choice AND df['realtime'] < 10,000,000 * steplen * (segment_choice + 1)
    # this ensures we only use data from the timeframe we care about
    gauss_target = df.loc[(df['realtime'] > 10000000 * steplen * segment_choice) & (df['realtime'] < 10000000 * steplen * (segment_choice + 1))]


        
    #Now we make a histogram out of our data - faster computations!
    # data_entries_1 is an array of the values of the histogram
    # bins_1 is an array of the bin edges (left edges)
    data_entries_1, bins_1 = np.histogram(gauss_target['adc'], bins=bins)


    #Parameters for background estimation -- fixed sidebands
    bg_width = 5.0
    bg_sigma = 1.0
    bg_center = peak#526#608.3#249.7#608.3 #526.5

    bg_hi_df = gauss_target.loc[(gauss_target['adc'] > (bg_center + (bg_sigma * bg_width))) & (gauss_target['adc'] < (bg_center + (bg_sigma * bg_width * 1.5)))]
    bg_lo_df = gauss_target.loc[(gauss_target['adc'] > (bg_center - (bg_sigma * bg_width * 1.5))) & (gauss_target['adc'] < (bg_center - (bg_sigma * bg_width)))]
    
    #Choosing a background section for subtraction. We choose the range between (center + estimated width) --> (center + estimated width * 3/2)
    bg_hi = len(bg_hi_df)
    #Similar on the low side - we want to cover 3.3 sigma total to approximately equal the width of the Gaussian.
    bg_lo = len(bg_lo_df)

##    bg_lo_bot = bg_lo_df['adc'].min()
##    bg_lo_top = bg_lo_df['adc'].max()
##    bg_hi_bot = bg_hi_df['adc'].min()
##    bg_hi_top = bg_hi_df['adc'].max()
    bg_lo_bot = bg_center - (bg_sigma * bg_width * 1.5)
    bg_lo_top = bg_center - (bg_sigma * bg_width)
    bg_hi_bot = bg_center + (bg_sigma * bg_width)
    bg_hi_top = bg_center + (bg_sigma * bg_width * 1.5)



    #subtract the background before fitting! A better Gaussian - fit fails in some cases without this!

    if step_func:
        #subtract the background before fitting! A better Gaussian - fit fails in some cases without this!
        # Step function way
        background_per_bin_hi = bg_hi / (bg_width * counts_per_kev * bg_sigma)
        background_per_bin_lo = bg_lo / (bg_width * counts_per_kev * bg_sigma)
        # add a 0 to be removed later (makes num of data entries = num of bins)
        data_entries_1_plus_0 = list(data_entries_1)
        data_entries_1_plus_0.append(0)
        hist_data = {'data entries': data_entries_1_plus_0, 'bins': bins}
        hist_df = pd.DataFrame(hist_data)
        #separate bins below and above peak
        data_entries_lo = hist_df.loc[hist_df['bins'] <= peak]
        data_entries_hi_plus_0 = hist_df.loc[hist_df['bins'] > peak]
        # subtract background from each of the histogram values
        bg_step_lo = data_entries_lo['data entries'] / background_per_bin_lo
        bg_step_hi_plus_0 = data_entries_hi_plus_0['data entries'] / background_per_bin_hi
        bg_step_hi_plus_0_lst = list(bg_step_hi_plus_0)
        del bg_step_hi_plus_0_lst[-1]
        bg_step_hi = bg_step_hi_plus_0_lst
        # last bin before step
        step_end = data_entries_lo['bins'].max()
        bg_step = np.concatenate([np.array(bg_step_lo), np.array(bg_step_hi)])
        popt3, pcov3 = curve_fit(fit_function, xdata=binscenters, ydata=bg_step, p0 = [200000, bg_center, 0.3])
        return_tup = (popt3, xspace, data_entries_1, bins, binscenters, bg_lo_bot, bg_lo_top, bg_hi_bot, bg_hi_top, bg_step, background_per_bin_lo, background_per_bin_hi, step_end)
    else:
        ### Isaac's way
        background_total = bg_hi + bg_lo
        background_per_bin = background_total / (bg_width * counts_per_kev * bg_sigma)
        # subtracts the background from each of the histogram values
        no_background = data_entries_1 - background_per_bin
        popt3, pcov3 = curve_fit(fit_function, xdata=binscenters, ydata=no_background, p0 = [200000, bg_center, 0.3])
        return_tup = (popt3, xspace, data_entries_1, bins, binscenters, bg_lo_bot, bg_lo_top, bg_hi_bot, bg_hi_top, no_background, background_per_bin)

    return return_tup


def create_animation(segment_choice, df, steplen, counts_per_kev, peak, step_func, fig, ax):
    '''
    Finds all values necessary for graphing histograms, lines, and gaussian
    
    Parameters
    ----------
    segment_choice : int
        Determines which segment of the whole dataset will be analyzed

    df : DataFrame
        Contains entire dataset
    
    steplen : int
        Length of a segment

    counts_per_kev : float
        Calibration constant for the detector used

    peak : float
        Expected peak energy in keV

    step_func : bool
        Determines whether a step function is used to calculate background energy level

    fig : Figure
        Graph

    ax : Axes
        Axes of graph
    '''
    ### extract the values from the tuple returned by find_graph_vals()
    # get values
    g_vals = find_graph_vals(segment_choice, df, steplen, counts_per_kev, peak, step_func)
    xspace = g_vals[1]
    stdev = abs(g_vals[0][2])
    mean = g_vals[0][1]
    B_val = g_vals[0][0]
    hist_bars_bg = g_vals[2]
    bins = g_vals[3]
    binscenters = g_vals[4]
    bg_lo_bot = g_vals[5]
    bg_lo_top = g_vals[6]
    bg_hi_bot = g_vals[7]
    bg_hi_top = g_vals[8]

    #plot initial lines and histograms
    bar_bg = ax.bar(binscenters, hist_bars_bg, width=bins[1] - bins[0], color='orange', label = "With background")

    gaussian, = ax.plot(xspace, fit_function(xspace, B_val, mean, stdev) + 0.1, label = "Gaussian + 0.1")

    bg_lo_bot_line = ax.axvline(bg_lo_bot, color="green", linestyle="--", label="Side bands")
    bg_lo_top_line = ax.axvline(bg_lo_top, color="green", linestyle="--")
    bg_hi_bot_line = ax.axvline(bg_hi_bot, color="green", linestyle="--")
    bg_hi_top_line = ax.axvline(bg_hi_top, color="green", linestyle="--")

    if step_func:
        bg_step = g_vals[9]
        bg_per_bin_lo = g_vals[10]
        bg_per_bin_hi = g_vals[11]
        step_end = g_vals[12]
        bar_no_bg = ax.bar(binscenters, bg_step, width=bins[1] - bins[0], color='navy', label = "Background subtracted - step function")
        bg_sub_line_hi, = ax.plot([step_end + 0.095, 5000], [bg_per_bin_hi, bg_per_bin_hi], color="red", linestyle="--", label=f"Background level >{step_end + 0.095:.4f}: {bg_per_bin_hi:.4f}") # +0.095 shifts line to end at bincenter
        bg_sub_line_lo, = ax.plot([0, step_end + 0.095], [bg_per_bin_lo, bg_per_bin_lo], color="cyan", linestyle="--", label=f"Background level <={step_end + 0.095:.4f}: {bg_per_bin_lo:.4f}")
        step_line, = ax.plot([step_end + 0.095, step_end + 0.095], [bg_per_bin_lo, bg_per_bin_hi], color="yellow", linestyle="--")
    else:
        no_background = g_vals[9]
        bg_per_bin = g_vals[10]
        bar_no_bg = ax.bar(binscenters, no_background, width=bins[1] - bins[0], color='navy', label = "Background subtracted")
        bg_sub_line = ax.axhline(bg_per_bin, color="red", linestyle="--", label=f"Background level: {bg_per_bin:.4f}")

    # animate
    def animate(segment_choice):
        '''
        Iterates through `segment_choice` and changes graph datapoints each frame
        
        segment_choice : int
            Current frame
        '''

        # extract values from the returned tuple
        # get values
        g_vals = find_graph_vals(segment_choice, df, steplen, counts_per_kev, peak, step_func)
        xspace = g_vals[1]
        sigma = abs(g_vals[0][2])
        center = g_vals[0][1]
        B_val = g_vals[0][0]
        hist_bars_bg = g_vals[2]
        bins = g_vals[3]
        binscenters = g_vals[4]


        # update the gaussian and histogram bar heights for each frame
        for rect, new_height in zip(bar_bg, hist_bars_bg):
            rect.set_height(new_height)
        
        gaussian.set_ydata(fit_function(xspace, B_val, center, sigma) + 0.1)

        # fixed sidebars so redundant
    ##    bg_lo_bot_line.set_xdata([bg_lo_bot])
    ##    bg_lo_top_line.set_xdata([bg_lo_top])
    ##    bg_hi_bot_line.set_xdata([bg_hi_bot])
    ##    bg_hi_top_line.set_xdata([bg_hi_top])

        if step_func:
            # use extra return values to plot the histogram with background subtracted and the step function
            bg_step = g_vals[9]
            bg_per_bin_lo = g_vals[10]
            bg_per_bin_hi = g_vals[11]
            step_end = g_vals[12]
            for rect, new_height in zip(bar_no_bg, bg_step):
                rect.set_height(new_height)
            bg_sub_line_hi.set_xdata([step_end + 0.095, 5000])
            bg_sub_line_hi.set_ydata([bg_per_bin_hi, bg_per_bin_hi])
            bg_sub_line_hi.set_label(f"Background level >{step_end + 0.095:.4f}: {bg_per_bin_hi:.4f}") #
            bg_sub_line_lo.set_xdata([0, step_end + 0.095])
            bg_sub_line_lo.set_ydata([bg_per_bin_lo, bg_per_bin_lo])
            bg_sub_line_lo.set_label(f"Background level <={step_end + 0.095:.4f}: {bg_per_bin_lo:.4f}")
            step_line.set_xdata([step_end + 0.095, step_end + 0.095])
            step_line.set_ydata([bg_per_bin_lo, bg_per_bin_hi])
        else:
            no_background = g_vals[9]
            bg_per_bin = g_vals[10]
            # one bg level
            # plot the histogram with background subtracted and the average background level
            for rect, new_height in zip(bar_no_bg, no_background):
                rect.set_height(new_height)
            bg_sub_line.set_ydata([bg_per_bin])
            bg_sub_line.set_label(f"Background level: {bg_per_bin:.4f}")   

        # update the legend
        ax.legend(loc="upper right", title = f"Segment {segment_choice}")


    # 2000 ms between frames, 10000 ms between cycles
    ani = animation.FuncAnimation(fig, animate, frames=range(int(max(df['realtime'])/(steplen * 10000000))), interval=2000, blit=False, repeat_delay=10000)

    # change for different peak/data
    plt.xlim(235, 265)
    plt.yscale("log")
    plt.ylim(0.07, 2100)
    plt.xlabel("Energy (keV)")
    plt.title(f"Gaussian shape over time (Xe-135m July 3 {peak} peak step function)")
    plt.legend(loc="upper right")

    # saving
    #ani.save(r"C:\Users\lozin\OneDrive - The University of Texas at Austin\NETL Xe 135m\Data\figures and animations\Gaussian shape over time Xe-135m July 3 249.6 peak step function.gif", writer='pillow', fps=0.5)

    plt.show()


def main():
    peak = 249.6
    print(f"Peak: {peak} keV")
    xlim_lower = 235 #float(input("Input the lower x limit of the graph to be displayed: ")) #235
    xlim_upper = 265 #float(input("Input the upper x limit of the graph to be displayed: ")) #265
    ylim_lower = 0.07 #float(input("Input the lower y limit of the graph to be displayed: ")) #0.07
    ylim_upper = 2100 #float(input("Input the upper y limit of the graph to be displayed (>0): ")) #2100
    step_func = True #input("Use step function? (yes or no) ")
    file = r"C:\Users\lozin\OneDrive - The University of Texas at Austin\NETL Xe 135m\Data\July 3\135m_3hr.Lis"
    ##detector = input("Did you use NAA or ClamShell?")
    ##while detector != "NAA" or detector != "ClamShell":
    ##    print("You must type NAA or ClamShell.")
    ##    detector = input("Did you use NAA or ClamShell?")
    ##if detector == "NAA":
    ##    counts_per_kev = 7.24
    ##else:
    ##    counts_per_kev = 5.347
    counts_per_kev = 5.347
    df = read_dataframe_file(file, counts_per_kev)
    steplen = 5000
    segment_choice = 1
    fig, ax = plt.subplots()
    create_animation(segment_choice, df, steplen, counts_per_kev, peak, step_func, fig, ax)


if __name__ == '__main__':
    main()
