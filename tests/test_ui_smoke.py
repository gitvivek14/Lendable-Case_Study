from __future__ import annotations

from streamlit.testing.v1 import AppTest


def test_streamlit_app_starts(project_root, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=30)
    app.run()
    assert not app.exception
    assert any("Ask the portfolio" in heading.value for heading in app.markdown)
    assert len(app.button) >= 5
    assert not any("Verified reports" in str(item.value) for item in app.markdown)


def test_hidden_verified_reports_page_starts(project_root) -> None:
    app = AppTest.from_file(str(project_root / "verified_reports_app.py"), default_timeout=30)
    app.run()
    assert not app.exception
    assert any("Verified portfolio reports" in heading.value for heading in app.markdown)
    assert len(app.button) == 5


def test_verified_reports_route_is_registered_but_hidden(project_root) -> None:
    entrypoint = (project_root / "app.py").read_text(encoding="utf-8")
    assert 'url_path="verified-reports"' in entrypoint
    assert 'visibility="hidden"' in entrypoint
    assert 'position="hidden"' in entrypoint
