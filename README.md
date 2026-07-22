Code for Xe-135m fitting and analysis - adaptable to any isotope

DESCRIPTION OF FILES:

deadtime_saver and deadtime_saver_multiple_files:
  scans the list mode files and calculates the deadtime based on the files' saved livetime. deadtime_saver can only handle one file but         deadtime_saver_multiple_files can process multiple files at once and stitch the deadtimes together.

manual_fit and manual_fit_with_step:
  manually fits a Gaussian distribution to the energy peaks of interest and does background subtraction. manual_fit_with_step can use a step function to subtract background.

gaussian_shape_animation:
  creates an animation of the peak of interest and includes the background-subtracted data.
