"""Enable `python -m example --input <csv_path>` execution."""

import sys

from example.cli import main

if __name__ == "__main__":
    sys.exit(main())
