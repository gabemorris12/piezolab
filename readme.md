# PiezoLab

PiezoLab is a Python package for analyzing piezoelectric transducers. It provides two tools:

- **Impedance analysis**: turn an impedance sweep into Butterworth-Van Dyke (BVD) equivalent circuit parameters
  (`R1`, `C0`, `Qm`, `C1`, `L1`), with optional nonlinear fitting.
- **Force calibration**: calibrate `d33` of a piezo stack read through a charge amplifier, using a reference force
  from a load frame, from Python or the command line.

## Installation

```bash
pip install piezolab
```

For an editable development install, clone the repository and run `pip install -e .`.

## Minimal Workflow

### Impedance Analysis

```python
import matplotlib.pyplot as plt

from piezolab import Impedance, get_data

frequency, magnitude, phase_deg = get_data("clean_resonant_data")

impedance = Impedance(frequency, magnitude, phase_deg)
impedance.least_squares_fit(resonance_weight=100)

impedance.plot_real()
impedance.plot_impedance()
impedance.summarize()

plt.show()
```

![image not found](https://github.com/gabemorris12/piezolab/raw/master/images/plot_real.png)

![image not found](https://github.com/gabemorris12/piezolab/raw/master/images/clean_data_impedance.png)

### Force Calibration

```python
import matplotlib.pyplot as plt

from piezolab.sensing import VoltageData, ForceData, ForceCalibration

voltage = VoltageData.from_csv('voltage.csv', feedback_capacitance=1.935e-6, feedback_resistance=20.73e6,
                               supply_voltage=5)
force = ForceData.from_csv('force.csv')

calibration = ForceCalibration(voltage, force, n_discs=10)
calibration.align()
calibration.resample()
calibration.fit()
calibration.summarize()

calibration.plot()
plt.show()
```

Or from the command line:

```bash
piezolab calibration -v voltage.csv -f force.csv -c 1.935e-6 -r 20.73e6 -n 10 -s 5
```

![image not found](https://github.com/gabemorris12/piezolab/raw/master/images/sensing_calibration.png)

## Impedance Analysis

`Impedance(frequency, impedance_magnitude, impedance_phase_deg)` takes the frequency in Hz, the magnitude in ohms, and
the phase in degrees. On creation it estimates the resonant (`fR`) and anti-resonant (`fA`) frequencies from the peaks
of the real admittance and real impedance, then estimates the BVD parameters from them.

The estimates can be refined with either fit:

- `curve_fit()`: fits the real and imaginary parts of the impedance with `scipy.optimize.curve_fit`.
- `least_squares_fit(resonance_weight=..., resonance_width=..., frequency_weights=...)`: a bounded least-squares fit
  that can weight the points near resonance more heavily. This is the better choice for noisy data or when the
  resonance region matters most.

Both accept `off_res_cap` to constrain `C0`: `True` estimates it from the low-frequency points, and a float sets it
directly. Pass a float if your low-frequency points are not far from resonance.

`plot_real()` and `plot_impedance()` plot the measured response (the latter with the fitted model overlaid), and
`summarize()` prints the parameters. Four sample datasets are available through `get_data()`: `clean_resonant_data`,
`clean_sweep_data`, `messy_sweep_data`, and `messy_resonant_data`.

The model assumes a single dominant resonance.

## Force Calibration

`piezolab.sensing` calibrates `d33` from a charge amplifier's output voltage and a reference load-frame force recorded
during the same test. The two records do not need to be triggered together or sampled at the same rate:

- `align()` finds the time offset between the records by cross-correlating their load and unload edges.
- `resample()` puts both on a common time array over the span they share.
- `fit()` fits `V = (d33*N/Cf)*F` through the origin, where `N` is the number of discs and `Cf` is the feedback
  capacitance. Clipped samples, unloaded samples, and fast load edges are left out of the fit.
- `predict_force(voltage)` converts a voltage to force with the fitted `d33`.

On the command line, `-c` is `Cf` in F, `-r` is `Rf` in ohms, `-n` is the number of discs, and `-s` (optional) is the
op amp supply voltage.

Assumptions:

- The amplifier has no bias voltage (it is not bipolar), so the output only spans 0 V to the supply voltage. Only
  compressive force is measured, and samples clipped at either rail are left out of the fit.
- Loading is quasi-static. The `Rf*Cf` droop is not compensated yet, so long holds bias `d33` low.
- Each CSV has its numeric data at the end of the file (header rows above it are skipped), with time in the first
  column and voltage or force in the second. Time must be in s, voltage in V, and force in N. No unit conversion is
  done.

## Example Scripts

- `examples/clean_data.py`: clean resonant data with weighted least-squares fitting
- `examples/messy_data.py`: messy sweep data with an automatically estimated off-resonance capacitance
- `examples/messy_resonant_data.py`: messy resonant data with a manually set off-resonance capacitance
- `examples/sensing_calibration.py`: `d33` force calibration from a voltage file and a force file

## Dependencies

`numpy`, `matplotlib`, and `scipy`.

## License

PiezoLab is licensed under the MIT License. See the [LICENSE](LICENSE) file for the full text.
