# Copyright 2026 Anonymous Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import sys
import logging
import logging.handlers
import traceback

base_dir = os.path.dirname(os.path.abspath(__file__))
logs_dir = os.path.normpath(os.path.join(base_dir, '..', '..', 'logs'))
os.makedirs(logs_dir, exist_ok=True)
LOG_FILENAME = os.path.join(logs_dir, 'yolf_framework.log')
LOG_LEVEL = logging.INFO

Logger = logging.getLogger("src.common")
Logger.setLevel(LOG_LEVEL)

if not Logger.handlers:
    # Console stream handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_formatter = logging.Formatter('%(asctime)s %(levelname)-8s [%(name)s] %(message)s')
    console_handler.setFormatter(console_formatter)
    Logger.addHandler(console_handler)

    # File handler
    try:
        file_handler = logging.handlers.TimedRotatingFileHandler(LOG_FILENAME, when="midnight", backupCount=5, delay=True)
        file_formatter = logging.Formatter(u'%(asctime)s %(levelname)-8s %(message)s')
        file_handler.setFormatter(file_formatter)
        Logger.addHandler(file_handler)
    except Exception:
        pass


def log_exception(e, title):
    exc_type, exc_value, exc_traceback = sys.exc_info()
    exception_data = traceback.format_exception(exc_type, exc_value, exc_traceback)
    exception_data.reverse()

    stack = traceback.format_stack()[:-2]
    stack.extend(exception_data)
    stack.reverse()

    reason = title + ' : ' + str(e)
    Logger.critical(reason.rstrip())
    for line in stack:
        lines = line.split('\n')
        for l in filter(None, lines):
            Logger.critical(l)
