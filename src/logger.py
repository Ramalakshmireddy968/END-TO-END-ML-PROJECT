
import logging
import os
from datetime import datetime


# Create logs folder
LOGS_DIR = "logs"
os.makedirs(LOGS_DIR, exist_ok=True)


# Create log file name with current date and time
LOG_FILE = f"{datetime.now().strftime('%Y_%m_%d_%H_%M_%S')}.log"

LOG_FILE_PATH = os.path.join(LOGS_DIR, LOG_FILE)


# Configure logging
logging.basicConfig(
    filename=LOG_FILE_PATH,
    format="[%(asctime)s] %(lineno)d %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)


# Create logger object
logger = logging.getLogger("ML_Project")
