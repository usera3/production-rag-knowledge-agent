# Deployment

## Local service

Run the API locally with:

```bash
python -m rag_agent.cli serve
```

The service exposes a demo page at `http://127.0.0.1:8000/`.

## Docker

The project includes a Dockerfile. The default container command starts `uvicorn` and serves the FastAPI application on port 8000.

## Configuration

Runtime configuration can be set with environment variables:

- `RAG_INDEX_PATH`
- `RAG_HOST`
- `RAG_PORT`
- `RAG_LOG_LEVEL`

## 中文说明

本地服务可以通过 `python -m rag_agent.cli serve` 启动。服务默认提供 FastAPI 接口和浏览器演示页面，演示页面地址是 `http://127.0.0.1:8000/`。

Dockerfile 会安装依赖、安装本项目包，并使用 `uvicorn rag_agent.api:app` 启动服务。

运行配置通过环境变量管理，包括 `RAG_INDEX_PATH`、`RAG_HOST`、`RAG_PORT` 和 `RAG_LOG_LEVEL`。
