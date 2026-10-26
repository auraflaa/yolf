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

import sys
import logging
import logging.handlers
import traceback
import os

from yolf.common.log_paths import get_log_file

LOG_FILENAME = get_log_file('yolf_s_predictor.log')
LOG_LEVEL = logging.INFO

Logger = logging.getLogger("yolf_s")
Logger.setLevel(LOG_LEVEL)

if not Logger.handlers:
    file_ready = False
    if LOG_FILENAME:
        try:
            handler = logging.handlers.TimedRotatingFileHandler(
                LOG_FILENAME, when="midnight", backupCount=5, delay=True
            )
            formatter = logging.Formatter(u'%(asctime)s %(levelname)-8s %(message)s')
            handler.setFormatter(formatter)
            Logger.addHandler(handler)
            file_ready = True
        except Exception:
            file_ready = False
    if not file_ready:
        # Fallback to standard console stream handler if file cannot be locked
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(logging.Formatter(u'%(asctime)s %(levelname)-8s %(message)s'))
        Logger.addHandler(console_handler)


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
