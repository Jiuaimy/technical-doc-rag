import logging
import os
from time import monotonic

from arq import cron
from arq.connections import RedisSettings
from arq.worker import run_worker

from ..db.session import create_database_engine
from ..ingestion.jobs import process_next


async def startup(context):
    context["engine"] = create_database_engine()


async def shutdown(context):
    await context["engine"].dispose()


async def drain_document_queue(context):
    until = monotonic() + 15
    while monotonic() < until and await process_next(context["engine"]):
        pass


class WorkerSettings:
    redis_settings = RedisSettings.from_dsn(os.getenv("KNOWFORGE_REDIS_URL", "redis://127.0.0.1:26379/0"))
    queue_name = "knowforge:ingestion"
    cron_jobs = [cron(drain_document_queue, second=set(range(0, 60, 2)), run_at_startup=True, timeout=150)]
    on_startup = startup
    on_shutdown = shutdown
    max_jobs = 1
    keep_result = 0
    log_results = False


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")
    run_worker(WorkerSettings)
