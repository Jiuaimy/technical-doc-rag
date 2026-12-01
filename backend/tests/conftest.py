from os import environ


# The existing integration suite also exercises the archived Agent endpoints.
environ.setdefault("KNOWFORGE_AGENT_EXTENSIONS", "on")
