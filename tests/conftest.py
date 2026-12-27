import tempfile
from pathlib import Path

from app.config import Settings, settings

# Tests describe the default behaviour, whatever this computer's own .env says.
_defaults = Settings(_env_file=None)
for _name in Settings.model_fields:
    setattr(settings, _name, getattr(_defaults, _name))

# And they never touch the real projects, or teach the time estimate with invented dubs.
_data = tempfile.TemporaryDirectory(prefix="dubline-tests-", ignore_cleanup_errors=True)
settings.dub_workdir = Path(_data.name)
settings.dub_delivery_dir = Path(_data.name) / "output"
