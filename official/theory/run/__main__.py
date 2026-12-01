"""CLI entry: PYTHONPATH=<repo root> theory <command> ...

Examples: ``op calibrate``, ``log compare``, ``theory estimate``, ``theory sample_report``.
"""

from theory.run.app import TopsModelRunner

if __name__ == "__main__":
    TopsModelRunner().run()


def main():
    TopsModelRunner().run()
