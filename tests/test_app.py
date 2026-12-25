from datetime import date

import pytest
from fastapi.testclient import TestClient

from srs.__main__ import main
from srs.demo import fill
from srs.store import Store
from srs.web import create_app


@pytest.fixture
def client(tmp_path):
    s = Store(tmp_path / "web.db")
    fill(s, date.today())
    s.close()
    return TestClient(create_app(tmp_path / "web.db"))


def test_page_plan_fits_the_time_and_recording_changes_it(client):
    d = client.get("/api/today?minutes=60").json()
    assert 0 < d["total"] <= 60 and d["total"] == sum(p["minutes"] for p in d["picks"])
    first = d["picks"][0]["id"]
    assert client.post(f"/api/items/{first}/done", json={"rating": 3}).status_code == 200
    again = client.get("/api/today?minutes=60").json()
    assert first not in [p["id"] for p in again["picks"]]           # 今天做过的，今天不再安排
    client.post("/api/undo", json={})
    assert client.get("/api/today?minutes=60").json() == d


def test_curve_shows_that_reviewing_helps(client):
    item = client.get("/api/today?minutes=60").json()["picks"][0]["id"]
    c = client.get(f"/api/items/{item}/curve").json()
    assert len(c["review"]) == len(c["skip"]) == 61
    assert all(a >= b for a, b in zip(c["review"], c["skip"]))


def test_bad_input_gets_a_clear_message(client):
    assert client.get("/api/items/999/curve").status_code == 400
    assert client.post("/api/items/999/done", json={"rating": 3}).status_code == 400
    assert client.post("/api/items/1/done", json={"rating": 9}).status_code == 422
    assert client.get("/api/today", headers={"host": "evil.example"}).status_code == 400


def test_command_line_from_adding_to_planning(tmp_path, capsys):
    db = ["--db", str(tmp_path / "x.db")]
    assert main([*db, "add", "二分查找", "--minutes", "15"]) == 0
    assert main([*db, "done", "1", "3"]) == 0
    assert main([*db, "today", "--minutes", "45"]) == 0
    assert "今天不用复习" in capsys.readouterr().out                 # 今天刚做过
    assert main([*db, "done", "1", "7"]) == 1
    assert "评分" in capsys.readouterr().err
    assert main([*db, "demo"]) == 1                                 # 不会覆盖已经有的数据


def test_demo_never_breaks_its_own_rules(tmp_path):
    s = Store(tmp_path / "d.db")
    out = fill(s, date(2027, 3, 1))
    assert (out["题"], out["做过"]) == (40, 34)
    per_day = s.db.execute("SELECT item_id, day, COUNT(*) AS n FROM reviews GROUP BY item_id, day HAVING n > 1").fetchall()
    assert per_day == []
