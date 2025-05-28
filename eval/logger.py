import os
import radiomics as rad
import logging


def set_logger(log_file_name):
    # Get the logger
    logger = rad.logger
    logger.setLevel(logging.DEBUG)  # set level to DEBUG to include debug log messages in log file

    # Write out all log entries to a file
    handler = logging.FileHandler(filename = os.path.join(os.path.dirname(__file__), f'../logs/{log_file_name}.txt'), mode='w')
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s: %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger

# logger = set_logger("pyradiomics_log")
# logger = set_logger("strain_log")