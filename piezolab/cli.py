"""
Command line interface for PiezoLab.

Example:
    piezolab calibration -v voltage.csv -f force.csv -c 1.935e-6 -r 20.73e6 -n 10 -s 5
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from .sensing import VoltageData, ForceData, ForceCalibration


def main(argv: list[str] | None = None):
    """
    Entry point for the ``piezolab`` command.

    :param argv: Command line arguments without the program name. None reads them from sys.argv.
    """
    parser = argparse.ArgumentParser(prog='piezolab', description='Tools for piezoelectric transducer analysis.')
    subparsers = parser.add_subparsers(dest='command', required=True)

    calibration_parser = subparsers.add_parser(
        'calibration',
        help='Calibrate d33 from a charge amplifier voltage file and a load frame force file.',
        description='Calibrate d33 from a charge amplifier voltage file (e.g. PicoScope) and a reference force file '
                    '(e.g. Frank Bacon). The files are aligned in time, resampled, and fit with V = (d33*N/Cf)*F. '
                    'Time must be in seconds, voltage in V and force in N. Only compressive force is considered.'
    )
    calibration_parser.add_argument('-v', '--voltage', required=True, type=Path,
                                    help='Path to the voltage CSV file (time in s, voltage in V).')
    calibration_parser.add_argument('-f', '--force', required=True, type=Path,
                                    help='Path to the force CSV file (time in s, force in N).')
    calibration_parser.add_argument('-c', '--capacitance', required=True, type=float,
                                    help='Feedback capacitance (Cf) in Farads.')
    calibration_parser.add_argument('-r', '--resistance', required=True, type=float,
                                    help='Feedback resistance (Rf) in Ohms.')
    calibration_parser.add_argument('-n', '--discs', required=True, type=int,
                                    help='Number of active discs in the stack (N).')
    calibration_parser.add_argument('-s', '--supply', type=float, default=None,
                                    help='Op amp supply voltage in Volts. Used to exclude samples clipped at the '
                                         'supply. Optional.')
    calibration_parser.set_defaults(handler=_calibration)

    args = parser.parse_args(argv)
    args.handler(args, calibration_parser)


def _calibration(args: argparse.Namespace, parser: argparse.ArgumentParser):
    """
    Run the calibration routine from the sensing_calibration.py example: read both files, align, resample, fit,
    print the summary and show the plot.

    :param args: Parsed command line arguments.
    :param parser: The calibration parser, used to report bad arguments.
    """
    for path in (args.voltage, args.force):
        if not path.is_file():
            parser.error(f'File not found: {path}')

    voltage = VoltageData.from_csv(args.voltage, feedback_capacitance=args.capacitance,
                                   feedback_resistance=args.resistance, supply_voltage=args.supply)
    force = ForceData.from_csv(args.force)

    calibration = ForceCalibration(voltage, force, n_discs=args.discs)
    calibration.align()
    calibration.resample()
    calibration.fit()
    calibration.summarize()

    calibration.plot()
    plt.show()


if __name__ == '__main__':
    main()
