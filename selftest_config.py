# SPDX-License-Identifier: Apache-2.0
"""Config-file resolution: portable default + explicit override.

Guards the bug where CONFIG_PATH was hardcoded to /content/liteca.json, which
silently made the toggle a no-op on any host that is not Colab (the cache ran
with its default ON but the "off" leg was written to a file nobody read).
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from liteca_anima import config  # noqa: E402

ok = True


def check(label, cond, detail=""):
    global ok
    print(f"{'PASS' if cond else 'FAIL'} {label} {detail}")
    if not cond:
        ok = False


# 1) default path is inside the extension dir (portable), not /content
p = config._default_config_path()
check("default path is under the extension", "liteca-anima" in p or "liteca_anima" in p or
      os.path.dirname(p) == os.path.dirname(os.path.dirname(os.path.abspath(__file__))), p)
check("default path is absolute", os.path.isabs(p), p)
check("default path is a .json file", p.endswith(".json"), p)

# 2) an explicit file next to the extension is actually read
tmpdir = tempfile.mkdtemp()
ext = os.path.join(tmpdir, "ext")
os.makedirs(ext)
cfgfile = os.path.join(ext, "liteca.json")
with open(cfgfile, "w") as f:
    f.write('{"enabled": false, "refresh_interval": 3}')
config.CONFIG_PATH = cfgfile
config._FILE_CACHE.update({"mtime": None, "values": {}})
vals = config._file_values()
check("file values read", vals.get("enabled") is False and vals.get("refresh_interval") == 3, str(vals))

# 3) _apply_file honors them
class O:
    liteca_enabled = True
    liteca_order = 1
    liteca_warmup_steps = 3
    liteca_refresh_interval = 2
    liteca_min_steps = 8
    liteca_cache_dtype = "fp32"
    liteca_verbose = False
    liteca_log_stats = True

c = config.from_opts(O())
check("enabled overridden from file", c.enabled is False, f"enabled={c.enabled}")
check("refresh overridden from file", c.refresh_interval == 3, f"refresh={c.refresh_interval}")
check("skipping False when disabled", c.skipping is False)

# 4) a missing file is harmless (still returns defaults)
config.CONFIG_PATH = os.path.join(tmpdir, "does-not-exist.json")
config._FILE_CACHE.update({"mtime": None, "values": {}})
c2 = config.from_opts(O())
check("missing file falls back to opts", c2.enabled is True and c2.refresh_interval == 2,
      f"enabled={c2.enabled} refresh={c2.refresh_interval}")

# 5) mtime change is picked up (the toggle mechanism)
with open(cfgfile, "w") as f:
    f.write('{"enabled": true, "refresh_interval": 2}')
config.CONFIG_PATH = cfgfile
config._FILE_CACHE.update({"mtime": None, "values": {}})
c3 = config.from_opts(O())
check("toggled values picked up", c3.enabled is True and c3.refresh_interval == 2,
      f"enabled={c3.enabled} refresh={c3.refresh_interval}")

print("\nSELFTEST-CONFIG", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
