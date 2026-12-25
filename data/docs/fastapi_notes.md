# FastAPI notes

FastAPI is a Python web framework built on Starlette and Pydantic. It generates OpenAPI documentation automatically at the /docs path.

Path operations are declared with decorators such as app.get and app.post. Request bodies are validated by Pydantic models, and invalid input returns a 422 status code.

Dependencies are declared with Depends and let you share logic such as database sessions or authentication between endpoints.

Run a FastAPI app in development with uvicorn main:app --reload. In production run several uvicorn workers behind a process manager or container orchestrator.
