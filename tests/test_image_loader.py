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

"""Security-focused tests for the remote image fetcher."""

import socket
import unittest
from unittest.mock import patch

from yolf.common.image_loader import MAX_URL_LENGTH, fetch_remote_image
from yolf.errors import InvalidImageError


class RemoteImageFetchTests(unittest.TestCase):
    def test_rejects_non_http_scheme(self):
        with self.assertRaises(InvalidImageError) as ctx:
            fetch_remote_image("ftp://example.com/image.jpg")
        self.assertEqual(ctx.exception.code, "URL_SCHEME_NOT_ALLOWED")

    def test_rejects_embedded_credentials(self):
        with self.assertRaises(InvalidImageError) as ctx:
            fetch_remote_image("https://user:secret@example.com/image.jpg")
        self.assertEqual(ctx.exception.code, "URL_CREDENTIALS_NOT_ALLOWED")
        self.assertEqual(ctx.exception.status_code, 403)

    def test_rejects_overlong_url(self):
        with self.assertRaises(InvalidImageError) as ctx:
            fetch_remote_image("https://example.com/" + "a" * MAX_URL_LENGTH)
        self.assertEqual(ctx.exception.code, "URL_TOO_LONG")

    def test_rejects_literal_private_address(self):
        with self.assertRaises(InvalidImageError) as ctx:
            fetch_remote_image("http://127.0.0.1/image.jpg")
        self.assertEqual(ctx.exception.code, "URL_HOST_NOT_ALLOWED")

    def test_rejects_private_dns_result(self):
        infos = [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                socket.IPPROTO_TCP,
                "",
                ("10.0.0.12", 80),
            )
        ]
        with patch("yolf.common.image_loader.socket.getaddrinfo", return_value=infos):
            with self.assertRaises(InvalidImageError) as ctx:
                fetch_remote_image("http://example.com/image.jpg")
        self.assertEqual(ctx.exception.code, "URL_HOST_NOT_ALLOWED")

    def test_content_length_cap_is_enforced_before_body_read(self):
        infos = [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                socket.IPPROTO_TCP,
                "",
                ("93.184.216.34", 80),
            )
        ]

        class FakeSocket:
            def settimeout(self, _timeout):
                pass

        class FakeResponse:
            status = 200
            reason = "OK"

            def getheader(self, name):
                if name == "Content-Length":
                    return "999999"
                if name == "Location":
                    return None
                return None

            def read(self, _size):
                raise AssertionError("body must not be read when Content-Length exceeds the cap")

        class FakeConnection:
            def __init__(self, *args, **kwargs):
                self.sock = None

            def request(self, *args, **kwargs):
                pass

            def getresponse(self):
                return FakeResponse()

            def close(self):
                pass

        with patch("yolf.common.image_loader.socket.getaddrinfo", return_value=infos):
            with patch(
                "yolf.common.image_loader.socket.create_connection",
                return_value=FakeSocket(),
            ):
                with patch(
                    "yolf.common.image_loader.http.client.HTTPConnection",
                    FakeConnection,
                ):
                    with self.assertRaises(InvalidImageError) as ctx:
                        fetch_remote_image(
                            "http://example.com/image.jpg", max_bytes=10
                        )
        self.assertEqual(ctx.exception.code, "IMAGE_TOO_LARGE")


if __name__ == "__main__":
    unittest.main()
