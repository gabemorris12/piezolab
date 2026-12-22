import csv
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import correlate, correlation_lags


class TimeSeries:
    units = ''

    def __init__(self, time: np.ndarray, values: np.ndarray, source: str | Path = '', label: str = ''):
        """
        Base container for a single channel of time-stamped data. ``VoltageData`` and ``ForceData`` inherit from this
        class so that the time handling (shifting, trimming, interpolating) is written once.

        Units: time must be in seconds. ``VoltageData`` values must be in Volts (V) and ``ForceData`` values in Newtons
        (N). No unit conversion is done anywhere, including in from_csv, so the data (or the CSV export) must already be
        in these units. The units are fixed by each subclass and are what the plots show.

        :param time: Time array in seconds
        :param values: Measured values at each time stamp
        :param source: Path of the file the data was read from (empty if created from arrays)
        :param label: Name of the measured quantity (used for plot labels)

        Instance attributes:
        - time: Time array in seconds
        - values: Measured values at each time stamp
        - label: Name of the measured quantity
        - units: (class attribute) Units of the measured quantity, fixed by the subclass: 'V' or 'N'
        - source: Path of the file the data was read from (empty if created from arrays)
        - raw_time: Copy of the original time array. Not changed by shift or trim.
        - raw_values: Copy of the original values. Not changed by trim.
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
        self.raw_time = np.array(time, copy=True)
        self.raw_values = np.array(values, copy=True)
        self.label = label
        self.source = source

        self.sample_rate = 1/np.mean(np.diff(self.time))
        self.time_offset = 0.0

    @classmethod
    def from_csv(cls, path: str | Path, time_column=0, value_column=1, **kwargs):
        """
        Read the data from a raw CSV file. The time column must be in seconds and the value column in the units of the
        class (V for VoltageData, N for ForceData). The values are read as they are, with no unit conversion.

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
        self.time = self.time + offset
        self.time_offset += offset

    def trim(self, start: float | None = None, end: float | None = None):
        """
        Keep only the data between two times. The original data stays in raw_time and raw_values.

        :param start: Start time in seconds. None keeps the beginning.
        :param end: End time in seconds. None keeps the end.
        """
        keep = np.ones_like(self.time, dtype=bool)
        if start is not None:
            keep &= self.time >= start
        if end is not None:
            keep &= self.time <= end

        self.time = self.time[keep]
        self.values = self.values[keep]

    def interpolate(self, time: np.ndarray, average: bool = True) -> np.ndarray:
        """
        Evaluate the data at new time stamps using linear interpolation. Time stamps outside the span of the record
        are returned as NaN.

        When the new time stamps are spaced further apart than the original samples (downsampling), the data is first
        smoothed with a moving average one new time step wide. Otherwise, linear interpolation would pick individual
        noisy samples and the noise would alias into the result.

        :param time: Time stamps in seconds at which to evaluate the data.
        :param average: Apply the moving average when downsampling.
        :return: The interpolated values.
        """
        values = self.values
        if average and len(time) > 1:
            window = int(round(np.mean(np.diff(time))*self.sample_rate))
            if window > 1:
                values = _moving_average(values, window)

        return np.interp(time, self.time, values, left=np.nan, right=np.nan)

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
    units = 'V'

    def __init__(self, time: np.ndarray, voltage: np.ndarray, source: str | Path = '',
                 supply_voltage: float | None = None, **kwargs):
        """
        Output voltage of the charge amplifier (for example, read by a PicoScope).

        The amplifier has no bias voltage, so the output only swings from 0 to the supply voltage and only compression
        is measured. The sensor is wired so that compression gives a positive output. In the passband,

            V = d33*N*F/Cf

        and below the passband the output decays with the time constant tau = Rf*Cf.

        Expected units: time in seconds, voltage in Volts (V), Cf in Farads and Rf in Ohms. For a PicoScope export, set
        the scope to save time in s and the channel in V, not ms or mV.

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
        - charge: Charge (Q = Cf*V) in Coulombs
        - compensated_voltage: Voltage with the Rf*Cf droop removed

        Instance methods (in addition to TimeSeries):
        - from_csv: (classmethod) Read a PicoScope CSV export.
        - compensate_droop: Undo the exponential decay caused by Rf.
        - saturated: Find the samples where the output is clipped at 0 V or at the supply voltage.
        """
        super().__init__(time, voltage, source=source, label='Voltage')
        self.feedback_capacitance = kwargs['feedback_capacitance']
        self.feedback_resistance = kwargs['feedback_resistance']
        self.supply_voltage = supply_voltage

        self.time_constant = self.feedback_resistance*self.feedback_capacitance
        self.cutoff_frequency = 1/(2*np.pi*self.time_constant)

        self.charge = None
        self.compensated_voltage = None

    @property
    def voltage(self) -> np.ndarray:
        return self.values

    def compensate_droop(self) -> np.ndarray:
        """
        Undo the exponential decay caused by the feedback resistor so that a held load reads as a constant voltage.

        :return: The compensated voltage array.
        """
        pass

    def saturated(self, tolerance: float = 0.05, voltage: np.ndarray | None = None) -> np.ndarray:
        """
        Find the samples where the output is clipped at 0 V or at the supply voltage. With no bias voltage, the output
        cannot go below 0 V, so a load that would drive it negative (for example, unloading after the output has
        drooped) reads as 0 V instead.

        :param tolerance: Distance in Volts from a rail that counts as clipped.
        :param voltage: Voltage array to check. None checks this record's own voltage.
        :return: Boolean mask that is True for clipped samples.
        """
        voltage = self.voltage if voltage is None else voltage
        clipped = voltage <= tolerance
        if self.supply_voltage is not None:
            clipped |= voltage >= self.supply_voltage - tolerance
        return clipped


class ForceData(TimeSeries):
    units = 'N'

    def __init__(self, time: np.ndarray, force: np.ndarray, source: str | Path = ''):
        """
        Reference force from a load frame (for example, a Frank Bacon machine). Compression is positive.

        Expected units: time in seconds and force in Newtons (N). If the load frame exports kN or lbf, convert the
        column to N before using it.

        :param time: Time array in seconds
        :param force: Load in Newtons
        :param source: Path of the file the data was read from (empty if created from arrays)

        Instance attributes (in addition to TimeSeries):
        - force: Alias of values

        Instance methods (in addition to TimeSeries):
        - from_csv: (classmethod) Read a Frank Bacon CSV export.
        """
        super().__init__(time, force, source=source, label='Force')

    @property
    def force(self) -> np.ndarray:
        return self.values


class ForceCalibration:
    def __init__(self, voltage_data: VoltageData, force_data: ForceData, n_discs: int = 1):
        """
        Calibrate the piezoelectric coefficient d33 from a voltage record and a reference force record of the same
        test. The two records are not triggered together and are sampled at different rates, so they are first lined
        up in time and put on a common time array before fitting

            V = (d33*N/Cf)*F

        Expected units: the voltage record in V, the force record in N and both time arrays in seconds (see TimeSeries).
        The results are then d33 in C/N, the sensitivity in V/N and predicted force in N.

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
        - r_squared: Coefficient of determination of the fit (V against F through the origin, over the masked samples)

        Instance methods:
        - align: Find the time offset between the two records.
        - resample: Put both records on a common time array.
        - fit: Fit d33 from the aligned data.
        - predict_force: Convert a voltage to force using the fitted d33.
        - plot: Plot the raw records, the aligned records, and the measured and predicted force.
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

        Both records are put on a grid at the slower of the two sample rates and differentiated, so that the sharp
        loading and unloading edges dominate. The derivatives are normalized and cross-correlated, and the lag of the
        correlation peak is the offset. A parabola through the peak and its two neighbors gives the offset to a
        fraction of a grid step. The slow droop of the uncompensated voltage barely changes its derivative, so the
        alignment does not need the droop to be removed first.

        Calling this again after the records are aligned finds an additional offset near zero, and time_offset stays
        the total shift applied to the voltage record.

        :return: The total time offset applied to the voltage record in seconds.
        """
        rate = min(self.voltage_data.sample_rate, self.force_data.sample_rate)

        def normalized_derivative(series: TimeSeries) -> np.ndarray:
            n = int(np.floor((series.time[-1] - series.time[0])*rate)) + 1
            grid = series.time[0] + np.arange(n)/rate
            derivative = np.gradient(series.interpolate(grid), grid)
            derivative -= np.mean(derivative)
            return derivative/np.linalg.norm(derivative)

        dv = normalized_derivative(self.voltage_data)
        df = normalized_derivative(self.force_data)

        correlation = correlate(df, dv, mode='full')
        lags = correlation_lags(len(df), len(dv), mode='full')
        peak = int(np.argmax(correlation))

        # Sub-sample refinement with a parabola through the peak and its neighbors
        fraction = 0.0
        if 0 < peak < len(correlation) - 1:
            y0, y1, y2 = correlation[peak - 1:peak + 2]
            denominator = y0 - 2*y1 + y2
            if denominator != 0:
                fraction = 0.5*(y0 - y2)/denominator

        # Lag of the grids plus the difference in the grids' start times
        offset = (lags[peak] + fraction)/rate + self.force_data.time[0] - self.voltage_data.time[0]
        self.voltage_data.shift(offset)
        self.time_offset = self.voltage_data.time_offset
        return self.time_offset

    def resample(self, sample_rate: float | None = None):
        """
        Put both records on a common time array over the time span they share.

        :param sample_rate: Sample rate of the common time array in Hz. None uses the slower of the two records.
        """
        if self.time_offset is None:
            self.align()

        if sample_rate is None:
            sample_rate = min(self.voltage_data.sample_rate, self.force_data.sample_rate)

        start = max(self.voltage_data.time[0], self.force_data.time[0])
        end = min(self.voltage_data.time[-1], self.force_data.time[-1])
        if end <= start:
            raise ValueError('The voltage and force records do not overlap in time. Check the alignment.')

        n = int(np.floor((end - start)*sample_rate)) + 1
        self.time = start + np.arange(n)/sample_rate
        self.voltage = self.voltage_data.interpolate(self.time)
        self.force = self.force_data.interpolate(self.time)

    def fit(self, min_force: float = 0.05, max_rate: float = 0.05, tolerance: float = 0.05) -> float:
        """
        Fit d33 from the aligned, resampled data with least squares through the origin,

            V = k*F,    k = sum(V*F)/sum(F^2),    d33 = k*Cf/N

        Only some samples are used (stored in self.mask). A sample is left out when:

        - The voltage is clipped at 0 V or at the supply voltage, since the voltage no longer follows the force there.
        - The force is below min_force times the peak force. Unloaded samples carry no information about the slope.
        - The force changes faster than max_rate times the peak rate of change. On the loading and unloading edges, a
          few milliseconds of alignment error becomes a large voltage error.

        :param min_force: Smallest force used, as a fraction of the peak force.
        :param max_rate: Largest |dF/dt| used, as a fraction of the peak |dF/dt|.
        :param tolerance: Distance in Volts from a rail that counts as clipped.
        :return: The fitted d33 in C/N.
        """
        if self.time is None:
            self.resample()

        rate = np.abs(np.gradient(self.force, self.time))
        self.mask = ~self.voltage_data.saturated(tolerance, voltage=self.voltage)
        self.mask &= self.force > min_force*np.max(self.force)
        # noinspection unsupported-operator
        self.mask &= rate < max_rate*np.max(rate)
        if not np.any(self.mask):
            raise ValueError('No samples are left to fit. Loosen min_force, max_rate or tolerance.')

        voltage, force = self.voltage[self.mask], self.force[self.mask]
        self.sensitivity = np.sum(voltage*force)/np.sum(force**2)
        self.d33 = self.sensitivity*self.voltage_data.feedback_capacitance/self.n_discs

        residual = voltage - self.sensitivity*force
        self.r_squared = 1 - np.sum(residual**2)/np.sum((voltage - np.mean(voltage))**2)
        return self.d33

    def predict_force(self, voltage: float | np.ndarray) -> float | np.ndarray:
        """
        Convert an amplifier voltage to force using the fitted d33,

            F = V*Cf/(d33*N)

        :param voltage: Amplifier output voltage in Volts.
        :return: Force in Newtons.
        """
        if self.d33 is None:
            self.fit()

        return voltage*self.voltage_data.feedback_capacitance/(self.d33*self.n_discs)

    def plot(self) -> tuple[plt.Figure, np.ndarray, list[Any]]:
        """
        Plot the calibration data in three stacked panels:

        1. The raw voltage and force records on their own clocks, before alignment.
        2. The voltage and force on the common time array after alignment and resampling.
        3. The force and the force predicted from the voltage with the fitted d33.

        :return: A tuple containing the matplotlib Figure, the array of three Axes objects (one per panel), and a list
                 of the two twin Axes holding the force in the first and second panels.
        """
        if self.d33 is None:
            self.fit()

        color_cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
        voltage_color, force_color = color_cycle[0], color_cycle[1]

        fig, ax = plt.subplots(nrows=3, ncols=1, layout='constrained')
        twin_ax = [ax[0].twinx(), ax[1].twinx()]

        # Panel 1: raw records, each on its own clock
        line1, = ax[0].plot(self.voltage_data.raw_time, self.voltage_data.raw_values, color=voltage_color,
                            label='Voltage (V)', zorder=2)
        line2, = twin_ax[0].plot(self.force_data.raw_time, self.force_data.raw_values, color=force_color,
                                 label='Force (N)', zorder=2)
        ax[0].legend(handles=[line1, line2], title='Raw (not aligned)', loc='upper left')

        # Panel 2: aligned and resampled onto the common time array
        line1, = ax[1].plot(self.time, self.voltage, color=voltage_color, label='Voltage (V)', zorder=2)
        line2, = twin_ax[1].plot(self.time, self.force, color=force_color, label='Force (N)', zorder=2)
        # noinspection string-format
        ax[1].legend(handles=[line1, line2], title=f'Aligned (offset = {self.time_offset:.4f} s)',
                     loc='upper left')

        for voltage_ax, force_ax in zip(ax[:2], twin_ax):
            voltage_ax.set_ylabel('Voltage (V)')
            force_ax.set_ylabel('Force (N)')
            force_ax.grid(visible=False)

        # Panel 3: measured force and the force predicted from the voltage
        ax[2].plot(self.time, self.force, color=force_color, label='Measured Force (N)', zorder=2)
        ax[2].plot(self.time, self.predict_force(self.voltage), color=voltage_color, ls='--',
                   label='Predicted Force (N)', zorder=2)
        # noinspection string-format
        ax[2].legend(title=f'$d_{{33}}$ = {self.d33*1e12:.1f} pC/N', loc='upper left')
        ax[2].set_ylabel('Force (N)')

        for axes in ax:
            axes.set_xlabel('Time (s)')

        return fig, ax, twin_ax

    def summarize(self):
        """
        Print a summary of the calibration.
        """
        if self.d33 is None:
            self.fit()

        force_error = self.force[self.mask] - self.predict_force(self.voltage[self.mask])
        rms_error = np.sqrt(np.mean(force_error**2))
        force_per_volt = self.voltage_data.feedback_capacitance/(self.d33*self.n_discs)

        # noinspection string-format
        print(f"""Force Calibration Summary
-------------------------
Voltage file:          {self.voltage_data.source}
Force file:            {self.force_data.source}
Feedback capacitance:  {self.voltage_data.feedback_capacitance:.4e} F
Feedback resistance:   {self.voltage_data.feedback_resistance:.4e} Ohm
Number of discs:       {self.n_discs}
Time offset:           {self.time_offset:.4f} s
Samples used in fit:   {np.sum(self.mask)} of {len(self.time)}
Sensitivity (V/F):     {self.sensitivity*1e3:.4f} mV/N
d33 per disc:          {self.d33*1e12:.2f} pC/N
R^2 (V vs F):          {self.r_squared:.5f}
RMS force error:       {rms_error:.2f} N (over the samples used in the fit)

Force from voltage:    F = Cf/(d33*N)*V = {force_per_volt:.2f} N/V * V""")


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """
    Centered moving average that keeps the length of the array. Near the ends, only the samples inside the array are
    averaged, so the ends are not pulled toward zero.

    :param values: Values to smooth.
    :param window: Number of samples in the window.
    :return: The smoothed values.
    """
    kernel = np.ones(window)
    return np.convolve(values, kernel, mode='same')/np.convolve(np.ones_like(values), kernel, mode='same')
