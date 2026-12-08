# Hinweise für Coding-Agenten

Lies zuerst **README.md, Abschnitt „Kurzeinweisung für Coding-Agenten“**. Dort stehen Aufbau, Datenfluss und
wie man ein neues Werkzeug hinzufügt. Die Projektziele (Fassaden, Revit-MCP) stehen in **docs/EXTENDING.md**.

Kurz:
- Studio starten: `Start.bat`. Tests: `.\.venv\Scripts\python.exe -m pytest -q`.
- Neue Laborwerkzeuge: `CATALOG` und `ToolRegistry._execute` in `scanbim/tools.py`, Logik in eigenem Modul, Test in `tests/`.
- Code und Kommentare auf Englisch, Dokumentation auf Deutsch.
- Nie committen: `data/`, Punktwolken, `.venv/`, Schlüssel, Revit-Modelle.
