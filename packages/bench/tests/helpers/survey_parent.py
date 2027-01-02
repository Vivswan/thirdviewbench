"""A parent for the pool test: two workers that print their pid and linger, under the stop convention, so a test can kill the parent and watch the workers go."""

import os
import sys
import time

from thirdviewbench.data.survey.worker.pool import worker_pool
from thirdviewbench.stopping import StoppedError, stopping_on_signal

# The workers the parent runs, each saying its pid.
WORKERS = 2

# Longer than any test waits: a worker still lingering when the parent goes is the bug.
LINGER_SECONDS = 60.0


def linger(seconds: float) -> None:
    """Say which process this is, then sleep.

    The pid and its line break go in one write: two workers share the one pipe, and print would make
    two writes of them under an unbuffered stdout, which under load interleave into a line of digits of
    both and a line of nothing.
    """

    os.write(sys.stdout.fileno(), f"{os.getpid()}\n".encode())
    time.sleep(seconds)


def main() -> int:
    """Run the two workers until a stop signal arrives, and exit as a shell would say it: 128 plus the signal."""

    try:
        with stopping_on_signal(), worker_pool(WORKERS) as pool:
            list(pool.map(linger, [LINGER_SECONDS] * WORKERS))
    except StoppedError as stopped:
        return 128 + stopped.signum

    return 0


if __name__ == "__main__":
    sys.exit(main())
