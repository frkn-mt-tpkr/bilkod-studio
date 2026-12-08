import pytest


@pytest.fixture(autouse=True)
def _private_speed_file(tmp_path, monkeypatch):
    """Tests use fake models: their tile speed must never end up in the real speed memory of this computer."""
    import app.sr_engine as sr

    monkeypatch.setattr(sr, "SPEED_FILE", tmp_path / "speed.json")
    monkeypatch.setattr(sr.upscaler, "sec_per_tile", dict(sr.upscaler.sec_per_tile))
    monkeypatch.setattr(sr.upscaler, "_speed_measured", dict(sr.upscaler._speed_measured))
