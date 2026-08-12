import logging

from src.main import main


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


if __name__ == "__main__":
    logger.info("Starting Market Data Explorer")
    
    try:
        main()
        logger.info("Pipeline completed successfully")

    except Exception:
        logger.exception("Pipeline failed")
        raise