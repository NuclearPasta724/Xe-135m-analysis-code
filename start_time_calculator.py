# -*- coding: utf-8 -*-
"""
Created on Sun Oct  5 15:31:11 2025

@author: elect
"""


import datetime
import struct

#This script shall extract the measurement start time from ORTEC list files.

#f= open("135m_3hr.Lis", mode = "rb")
#f = open("135m_3hrto8hr.Lis", mode = 'rb')
f = open("135m_8hrto25hr.Lis", mode = 'rb')

#f= open("Overnight Count 2D stand tPNT list.Lis", mode = "rb")

 
# Reading file data with read() method
header = f.read(256)

starttime = header[8:16]
f.close()

#print(starttime)

def ole_date_to_utc_datetime(ole_date_value):
    """Converts an OLE Automation date to a UTC datetime object."""
    OLE_DATE_EPOCH = datetime.datetime(1899, 12, 30, 0, 0, 0, tzinfo=datetime.timezone.utc)
    time_delta = datetime.timedelta(days=float(ole_date_value))
    utc_datetime = OLE_DATE_EPOCH + time_delta
    return utc_datetime

# Example usage
ole_date = struct.unpack('d', starttime)[0]
utc_dt = ole_date_to_utc_datetime(ole_date)



print(utc_dt)