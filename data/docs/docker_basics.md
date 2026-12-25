# Docker basics

A Dockerfile describes how to build an image. Each instruction such as FROM, COPY and RUN creates a layer, and unchanged layers are cached.

Docker Compose defines multi-container applications in a docker-compose.yml file. Start every service with docker compose up.

Use a .dockerignore file to keep virtual environments and secrets out of the build context. Pass secrets at runtime through environment variables rather than baking them into the image.
