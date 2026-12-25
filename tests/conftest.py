from app.config import Settings, settings

# Tests describe the default behaviour, whatever this computer's own .env says.
_defaults = Settings(_env_file=None)
for _name in Settings.model_fields:
    setattr(settings, _name, getattr(_defaults, _name))
