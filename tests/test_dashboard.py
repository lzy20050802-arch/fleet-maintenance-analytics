from pathlib import Path

import pytest


@pytest.mark.skipif(
    not Path("results/test.csv").exists(), reason="run.py must complete first"
)
def test_dashboard():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(
        str(Path("dashboard/app.py").resolve()), default_timeout=40
    ).run()
    assert not app.exception and not app.warning
    assert app.metric[0].value == "5,045"
    app.radio[0].set_value("预计正降幅")
    app.number_input[1].set_value(70)
    app.sidebar.selectbox[0].select_index(1)
    app.run()
    assert not app.exception and not app.warning
    assert app.metric[0].value == "5,046"
