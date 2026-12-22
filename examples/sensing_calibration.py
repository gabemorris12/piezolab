"""
This example uses the data from the Fhold ladder experiment. As of now, this code assumes the amplifier is not bi-polar,
so only compressive forces are considered.
"""
from piezolab.sensing import VoltageData, ForceData, ForceCalibration
import matplotlib.pyplot as plt

# plt.style.use('../maroon_py.mplstyle')

voltage = VoltageData.from_csv('../data/Fhold_ladder_picoscope.csv', feedback_capacitance=1.935e-6,
                               feedback_resistance=20.73e6, supply_voltage=5)
force = ForceData.from_csv('../data/Fhold_ladder_frankbacon.csv')

calibration = ForceCalibration(voltage, force, n_discs=10)
calibration.align()
calibration.resample()
calibration.fit()
calibration.summarize()

calibration.plot()
plt.show()
