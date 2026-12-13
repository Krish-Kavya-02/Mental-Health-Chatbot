# Chat screenshots

Use the fixture route for repeatable captures:

```text
http://127.0.0.1:8501/?fixture=reference
```

Capture desktop at 1672×941 and phone at 390px wide after the Streamlit page
has connected. The fixture supplies the exact 10:24 AM / 10:25 AM / 10:26 AM
conversation, three suggestions, and an empty notes card. The automated worker
run verified the fixture DOM with Streamlit AppTest; its browser panel did not
support the local websocket, so no binary capture is committed from this run.
