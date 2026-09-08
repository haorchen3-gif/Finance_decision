# macOS 运行说明

项目由两部分组成：`Financial-MCP-Agent` 是多 Agent 客户端，旁边的
`a-share-mcp-is-just-i-need` 是 A 股 MCP 数据服务。两者现在共用同一个
Python 虚拟环境，MCP 路径会按项目位置自动计算，不再依赖 Windows 路径。

## 1. 使用 Conda 环境

项目使用已创建的 Conda 环境 `niuniu`（Python 3.12）。在终端执行：

```bash
conda activate niuniu
cd /Users/hnn/Desktop/Finance_decision/Financial-MCP-Agent
python -m pip install -r requirements.txt
```

正常激活后，终端开头会显示 `(niuniu)`。可用以下命令核对：

```bash
which python
python --version
```

预期 Python 路径为 `/opt/anaconda3/envs/niuniu/bin/python`。原项目 `.venv`
保留作为备用，日常运行时无需再激活它。

当前 `.env` 已放在本目录，至少需要配置：

```dotenv
OPENAI_COMPATIBLE_API_KEY=...
OPENAI_COMPATIBLE_BASE_URL=...
OPENAI_COMPATIBLE_MODEL=...
USE_LOCAL_MODEL=api
```

如果使用 DeepSeek，当前项目配置为：

```dotenv
OPENAI_COMPATIBLE_API_KEY=你的_DeepSeek_API_Key
OPENAI_COMPATIBLE_BASE_URL=https://api.deepseek.com
OPENAI_COMPATIBLE_MODEL=deepseek-v4-flash
USE_LOCAL_MODEL=api
```

项目在 DeepSeek V4 上会自动关闭思考模式，以兼容当前的 LangChain 多轮工具调用。

不要提交 `.env`；仓库的 `.gitignore` 已忽略它。
把三个 `your_...` 占位值替换为真实配置后，再执行 `chmod 600 .env` 限制密钥文件权限。

## 2. 分层验证

先确认 Python 模块和 MCP 工具可以加载：

```bash
python -c "import src.main; print('imports ok')"
python -m src.tools.mcp_client
```

再直接调用 Baostock 工具（这一步需要联网）：

```bash
python test_mcp_tool_call.py --code sh.600519 \
  --start-date 2024-07-01 --end-date 2024-07-10
```

最后运行完整工作流：

```bash
python -m src.main --command "分析贵州茅台(600519)"
```

不传 `--command` 会进入交互输入模式。

## 3. VS Code

选择解释器：

```text
/opt/anaconda3/envs/niuniu/bin/python
```

运行命令时把工作目录设为 `Financial-MCP-Agent`。如果终端提示找不到模块，通常是
没有激活 `niuniu`，或当前目录停留在外层 `Finance_decision`。

## 4. 可选本地模型

Mac 首次跑通建议保持 `USE_LOCAL_MODEL=api`。如果以后使用本地 FinR1，再安装：

```bash
python -m pip install -r requirements-local-model.txt
```

并在 `.env` 增加 `FINR1_MODEL_PATH=/你的/FinR1/目录`。本地模型对内存要求较高，
Apple Silicon 应确认模型规模适合本机内存。

新闻爬虫里的本地风险/情感模型同样是可选的；需要时再配置
`QWEN_BASE_MODEL_PATH`、`QWEN_RISK_MODEL_PATH` 和
`QWEN_SENTIMENT_MODEL_PATH`。未配置时新闻仍可抓取，只跳过这两项本地打分。

Baostock 使用独立 TCP 服务；若当前网络无法访问，连接和接收步骤默认各有 10 秒
socket 超时，不会再无限卡住。可通过 `.env` 的 `BAOSTOCK_TIMEOUT_SECONDS` 调整。
项目会使用跨进程文件锁串行化 Baostock 会话，避免四个 Agent 并发连接触发访问限制。
如果工具返回登录或连接错误，ReAct 流程会立即熔断，不会反复消耗 API 用量。
