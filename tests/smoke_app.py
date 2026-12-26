from streamlit.testing.v1 import AppTest
at = AppTest.from_file("../app.py", default_timeout=300).run()
print("portfolio:", [e.value[:300] for e in at.exception])
at.sidebar.radio[0].set_value("Single branch").run(); print("single:", [e.value[:300] for e in at.exception])
