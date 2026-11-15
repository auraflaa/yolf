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

"""
Test Configuration Hierarchy and Overrides
===========================================
Ensures default configs live in YAML config files and not code, and can be cleanly
overridden by server args and request parameters.
"""

import importlib.resources
import unittest

import yaml


class TestConfigOverrides(unittest.TestCase):

    def test_yaml_files_exist_with_host_and_port(self):
        """Every installed package must ship its config.yaml as package data."""
        modules = [
            ('yolf', 8000),
            ('yolf_a', 8001),
            ('yolf_s', 8033),
        ]

        for mod_name, expected_port in modules:
            config_file = importlib.resources.files(mod_name).joinpath('config.yaml')
            self.assertTrue(
                config_file.is_file(),
                f"Missing packaged config.yaml for {mod_name}",
            )
            cfg = yaml.safe_load(config_file.read_text(encoding='utf-8'))
            self.assertIn('host', cfg, f"{mod_name} config.yaml missing 'host'")
            self.assertIn('port', cfg, f"{mod_name} config.yaml missing 'port'")
            self.assertEqual(cfg['port'], expected_port, f"{mod_name} default port mismatch in config.yaml")
            self.assertEqual(cfg['host'], '0.0.0.0', f"{mod_name} default host mismatch in config.yaml")

    def test_yolf_merge_params_hierarchy(self):
        """Test YOLF config hierarchy: yaml defaults < server args < request params."""
        from yolf.config import Config

        # 1. Defaults from config.yaml
        cfg1 = Config().merge_params()
        self.assertEqual(cfg1['port'], 8000)
        self.assertEqual(cfg1['ocl'], 'image')
        self.assertEqual(cfg1['alpha_c'], 1.0)

        # 2. Server args override config.yaml
        cfg2 = Config().merge_params(server_config={'PORT': 9000, 'ALPHA_C': 0.8})
        self.assertEqual(cfg2['port'], 9000)
        self.assertEqual(cfg2['alpha_c'], 0.8)
        self.assertEqual(cfg2['ocl'], 'image')

        # 3. Request params override server args & config.yaml
        cfg3 = Config().merge_params(server_config={'PORT': 9000, 'ALPHA_C': 0.8}, request_payload={'alpha_c': 0.5, 'ocl': 'box'})
        self.assertEqual(cfg3['port'], 9000)
        self.assertEqual(cfg3['alpha_c'], 0.5)
        self.assertEqual(cfg3['ocl'], 'box')

    def test_preset_does_not_override_explicit_server_or_request_values(self):
        """Presets are defaults; explicit server and request values win."""
        from yolf.config import Config

        server_wins = Config().merge_params(
            server_config={'confidence': 0.9},
            request_payload={'preset': 'campaign_v3'},
        )
        self.assertEqual(server_wins['confidence'], 0.9)

        request_wins = Config().merge_params(
            request_payload={'preset': 'campaign_v3', 'confidence': 0.3}
        )
        self.assertEqual(request_wins['confidence'], 0.3)

    def test_yolf_a_merge_params_hierarchy(self):
        """Test YOLF-A config hierarchy."""
        from yolf_a.config import Config

        cfg1 = Config().merge_params()
        self.assertEqual(cfg1['port'], 8001)
        self.assertEqual(cfg1['ocl'], 'image')
        self.assertEqual(cfg1['alpha_c'], 1.0)

        cfg2 = Config().merge_params(server_config={'PORT': 8080}, request_payload={'alpha_c': 0.4, 'port': 9001})
        self.assertEqual(cfg2['port'], 9001)
        self.assertEqual(cfg2['alpha_c'], 0.4)

    def test_yolf_s_merge_params_hierarchy(self):
        """Test YOLF-S config hierarchy."""
        from yolf_s.config import Config

        cfg1 = Config().merge_params()
        self.assertEqual(cfg1.get('port'), 8033)
        self.assertEqual(cfg1.get('routing'), True)
        self.assertEqual(cfg1.get('alpha_c'), 1.0)

        cfg2 = Config().merge_params(server_config={'port': 8050}, request_payload={'port': 9033, 'alpha_c': 0.6})
        self.assertEqual(cfg2.get('port'), 9033)
        self.assertEqual(cfg2.get('alpha_c'), 0.6)


if __name__ == '__main__':
    unittest.main()
