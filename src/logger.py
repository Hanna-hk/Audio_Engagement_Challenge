"""Logging setup for the project.

Importing this module configures the standard `logging` module. Every run
writes to a new file named after the start time, for example
`logs/12_20_2026_14_30_05.log`.

Usage:
    from src.logger import logging
    logging.info("Message")
"""

import logging
import os
from datetime import datetime

# Name of the log file: the date and time when the program started.
LOG_FILE=f"{datetime.now().strftime('%m_%d_%Y_%H_%M_%S')}.log"

# The `logs/` folder is created if it does not exist.
logs_dir=os.path.join(os.getcwd(), "logs")
os.makedirs(logs_dir,exist_ok=True)

LOG_FILE_PATH=os.path.join(logs_dir, LOG_FILE)

logging.basicConfig(
    filename=LOG_FILE_PATH,
    format="[ %(asctime)s ] - %(lineno)d %(name)s - %(message)s",
    level=logging.INFO,

)
logger = logging.getLogger("first_ml_project")
