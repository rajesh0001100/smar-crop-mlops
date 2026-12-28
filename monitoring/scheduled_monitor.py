
import time
import subprocess
import sys
from datetime import datetime

INTERVAL_SECONDS = 24 * 60 * 60

SCRIPT = "monitoring/drift_report.py"


def run_monitoring():

    print("\nStarting scheduled drift monitoring...")
    print("Time:", datetime.now())

    result = subprocess.run(
        [sys.executable, SCRIPT],
        check=False
    )

    if result.returncode == 0:
        print("Monitoring completed successfully.")
    else:
        print(
            "Monitoring failed. Exit code:",
            result.returncode
        )


if __name__ == "__main__":

    print("Automated drift monitoring started.")
    print("Schedule: Every 24 hours.")

    while True:

        run_monitoring()

        print("Next monitoring cycle in 24 hours.")

        time.sleep(INTERVAL_SECONDS)
