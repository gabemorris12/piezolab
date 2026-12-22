import csv
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


class TimeSeries:
    def __init__(self, time: np.ndarray, values: np.ndarray, source: str | Path = '', label: str = '', units: str = ''):
        """
        Base container for a single channel of time-stamped data. ``VoltageData`` and ``ForceData`` inherit from this
        class so that the time handling (shifting, trimming, interpolating) is written once.

        :param time: Time array in seconds
        :param values: Measured values at each time stamp
        :param source: Path of the file the data was read from (empty if created from arrays)
        :param label: Name of the measured quantity (used for plot labels)
        :param units: Units of the measured quantity (used for plot labels)

        Instance attributes:
        - time: Time array in seconds
        - values: Measured values at each time stamp
        - label: Name of the measured quantity
        - units: Units of the measured quantity
        - source: Path of the file the data was read from (empty if created from arrays)
        - sample_rate: Average sample rate in Hz
        - time_offset: Total time shift that has been applied to the original time array in seconds

        Instance methods:
        - from_csv: (classmethod) Read the data from a raw CSV file.
        - shift: Shift the time array by a constant offset.
        - trim: Keep only the data between two times.
        - interpolate: Evaluate the data at new time stamps.
        - plot: Plot the data against time.
        """
        self.time = time
        self.values = values
        self.label = label
        self.units = units
        self.source = source

        self.sample_rate = 1/np.mean(np.diff(self.time))
        self.time_offset = 0.0

    @classmethod
    def from_csv(cls, path: str | Path, time_column=0, value_column=1, **kwargs):
        """
        Read the data from a raw CSV file.

        :param path: Path to the CSV file.
        :param time_column: Index of the column containing the time stamps.
        :param value_column: Index of the column containing the measured values (i.e. voltage or load).
        :param kwargs: Passed to the class constructor.
        :return: A new instance populated from the file.
        """
        with open(path, 'r', newline='') as f:
            reader = csv.reader(f)
            data = list(reader)

        data.reverse()
        time, values = [], []

        for row in data:
            try:
                if not any(cell.strip() for cell in row):
                    continue

                time.append(float(row[time_column]))
                values.append(float(row[value_column]))
            except (ValueError, IndexError):
                break

        time.reverse()
        values.reverse()

        return cls(np.array(time), np.array(values), source=path, **kwargs)

    def shift(self, offset: float):
        """
        Shift the time array by a constant offset.

        :param offset: Time in seconds to add to every time stamp.
        """
        pass

    def trim(self, start: float | None = None, end: float | None = None):
        """
        Keep only the data between two times.

        :param start: Start time in seconds. None keeps the beginning.
        :param end: End time in seconds. None keeps the end.
        """
        pass

    def interpolate(self, time: np.ndarray) -> np.ndarray:
        """
        Evaluate the data at new time stamps.

        :param time: Time stamps in seconds at which to evaluate the data.
        :return: The interpolated values.
        """
        pass

    def plot(self, ax: plt.Axes | None = None) -> tuple[Any, plt.Axes]:
        """
        Plot the data against time.

        :param ax: Optional matplotlib Axes to draw on. A new figure is made if None.
        :return: A tuple containing the matplotlib Figure and Axes.
        """
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        ax.plot(self.time, self.values, label=f'{self.label} ({self.units})')
        ax.set_xlabel('Time (s)')
        ax.legend()

        return fig, ax


class VoltageData(TimeSeries):
    def __init__(self, time: np.ndarray, voltage: np.ndarray, source: str | Path = '',
                 supply_voltage: float | None = None, **kwargs):
        """
        Output voltage of the charge amplifier (for example, read by a PicoScope).

        The amplifier has no bias voltage, so the output only swings from 0 to the supply voltage and only compression
        is measured. The sensor is wired so that compression gives a positive output. In the passband,

            V = d33*N*F/Cf

        and below the passband the output decays with the time constant tau = Rf*Cf.

        :param time: Time array in seconds
        :param voltage: Amplifier output voltage in Volts
        :param source: Path of the file the data was read from (empty if created from arrays)
        :param supply_voltage: Op amp supply voltage in Volts. Used to flag saturated samples. None skips the check.

        Instance attributes (in addition to TimeSeries):
        - voltage: Alias of values
        - feedback_capacitance: Feedback capacitance (Cf) in Farads (required)
        - feedback_resistance: Feedback resistance (Rf) in Ohms (required)
        - supply_voltage: Op amp supply voltage in Volts
        - time_constant: Feedback time constant (tau = Rf*Cf) in seconds
        - cutoff_frequency: Low-frequency corner (f_L = 1/(2*pi*Rf*Cf)) in Hz
        - baseline: Zero-load voltage offset in Volts
        - charge: Charge (Q = Cf*V) in Coulombs
        - compensated_voltage: Voltage with the Rf*Cf droop removed

        Instance methods (in addition to TimeSeries):
        - from_csv: (classmethod) Read a PicoScope CSV export.
        - remove_baseline: Find and subtract the zero-load voltage offset.
        - compensate_droop: Undo the exponential decay caused by Rf.
        - saturated: Find the samples where the output is clipped at 0 V or at the supply voltage.
        """
        super().__init__(time, voltage, source=source, label='Voltage', units='V')
        self.feedback_capacitance = kwargs['feedback_capacitance']
        self.feedback_resistance = kwargs['feedback_resistance']
        self.supply_voltage = supply_voltage

        self.time_constant = self.feedback_resistance*self.feedback_capacitance
        self.cutoff_frequency = 1/(2*np.pi*self.time_constant)

        self.baseline = 0.0
        self.charge = None
        self.compensated_voltage = None

    @property
    def voltage(self) -> np.ndarray:
        return self.values

    def remove_baseline(self, window: tuple[float, float] | None = None):
        """
        Find and subtract the zero-load voltage offset.

        :param window: Time window (start, end) in seconds known to be unloaded. None uses the start of the record.
        """
        pass

    def compensate_droop(self) -> np.ndarray:
        """
        Undo the exponential decay caused by the feedback resistor so that a held load reads as a constant voltage.

        :return: The compensated voltage array.
        """
        pass

    def saturated(self, tolerance: float = 0.01) -> np.ndarray:
        """
        Find the samples where the output is clipped at 0 V or at the supply voltage.

        :param tolerance: Distance in Volts from a rail that counts as clipped.
        :return: Boolean mask that is True for clipped samples.
        """
        pass


class ForceData(TimeSeries):
    def __init__(self, time: np.ndarray, force: np.ndarray, source: str | Path = ''):
        """
        Reference force from a load frame (for example, a Frank Bacon machine). Compression is positive.

        :param time: Time array in seconds
        :param force: Load in Newtons
        :param source: Path of the file the data was read from (empty if created from arrays)

        Instance attributes (in addition to TimeSeries):
        - force: Alias of values
        - baseline: Zero-load force offset in Newtons

        Instance methods (in addition to TimeSeries):
        - from_csv: (classmethod) Read a Frank Bacon CSV export.
        - remove_baseline: Find and subtract the zero-load force offset.
        """
        super().__init__(time, force, source=source, label='Force', units='N')

        self.baseline = 0.0

    @property
    def force(self) -> np.ndarray:
        return self.values

    def remove_baseline(self, window: tuple[float, float] | None = None):
        """
        Find and subtract the zero-load force offset.

        :param window: Time window (start, end) in seconds known to be unloaded. None uses the end of the record.
        """
        pass


class ForceCalibration:
    def __init__(self, voltage_data: VoltageData, force_data: ForceData, n_discs: int = 1):
        """
        Calibrate the piezoelectric coefficient d33 from a voltage record and a reference force record of the same
        test. The two records are not triggered together and are sampled at different rates, so they are first lined
        up in time and put on a common time array before fitting

            V = (d33*N/Cf)*F

        :param voltage_data: Amplifier output voltage
        :param force_data: Reference force from the load frame
        :param n_discs: Number of active discs in the stack (N)

        Instance attributes:
        - voltage_data: The VoltageData object
        - force_data: The ForceData object
        - n_discs: Number of active discs in the stack (N)
        - time_offset: Time in seconds added to the voltage record to line it up with the force record
        - time: Common time array in seconds
        - voltage: Voltage on the common time array in Volts
        - force: Force on the common time array in Newtons
        - mask: Boolean mask of the common samples used in the fit (excludes clipped and unloaded samples)
        - sensitivity: Fitted sensitivity (V/F = d33*N/Cf) in V/N
        - d33: Fitted piezoelectric coefficient per disc in C/N
        - r_squared: Coefficient of determination of the fit

        Instance methods:
        - align: Find the time offset between the two records.
        - resample: Put both records on a common time array.
        - fit: Fit d33 from the aligned data.
        - predict_force: Convert a voltage to force using the fitted d33.
        - plot_alignment: Plot both records against time after alignment.
        - plot_calibration: Plot voltage against force with the fitted line.
        - summarize: Print a summary of the calibration.
        """
        self.voltage_data = voltage_data
        self.force_data = force_data
        self.n_discs = n_discs

        self.time_offset = None
        self.time = None
        self.voltage = None
        self.force = None
        self.mask = None

        self.sensitivity = None  # V/N
        self.d33 = None  # C/N
        self.r_squared = None

    def align(self) -> float:
        """
        Find the time offset between the voltage and force records and apply it to the voltage record.

        :return: The time offset in seconds.
        """
        pass

    def resample(self, sample_rate: float | None = None):
        """
        Put both records on a common time array over the time span they share.

        :param sample_rate: Sample rate of the common time array in Hz. None uses the slower of the two records.
        """
        pass

    def fit(self) -> float:
        """
        Fit d33 from the aligned, resampled data.

        :return: The fitted d33 in C/N.
        """
        pass

    def predict_force(self, voltage: float | np.ndarray) -> float | np.ndarray:
        """
        Convert an amplifier voltage to force using the fitted d33.

        :param voltage: Amplifier output voltage in Volts.
        :return: Force in Newtons.
        """
        pass

    def plot_alignment(self) -> tuple[plt.Figure, Any, Any]:
        """
        Plot the voltage and force records against time after alignment.

        :return: A tuple containing the matplotlib Figure and the two Axes objects for voltage and force.
        """
        pass

    def plot_calibration(self) -> tuple[plt.Figure, Any]:
        """
        Plot voltage against force with the fitted line.

        :return: A tuple containing the matplotlib Figure and Axes.
        """
        pass

    def summarize(self):
        """
        Print a summary of the calibration.
        """
        pass
