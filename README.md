# A 股多智能体金融分析系统

这是一个基于 **LangGraph、MCP、Baostock 和 OpenAI-compatible API** 构建的 A 股研究项目。用户输入股票名称或代码后，系统会并行执行基本面、技术面、估值和新闻分析，再生成综合报告，并通过投资假设压力测试检查结论所依赖的数据和假设。

> 本项目用于学习、研究和辅助信息整理，不构成任何投资建议。模型输出可能存在遗漏、错误或时效性问题，请以交易所公告和上市公司定期报告为准。

## 主要功能

- 自动识别 A 股公司名称与六位股票代码
- 通过 MCP 服务调用 Baostock 行情、财务和证券基础数据
- 并行运行基本面、技术面、估值、新闻四类分析 Agent
- 汇总不同 Agent 的结果并生成 Markdown 报告
- 对最终结论进行假设压力测试，标记数据缺口和脆弱假设
- 保存每次运行的报告、Agent 状态和模型调用日志，便于排查问题
- 支持 DeepSeek 等 OpenAI-compatible API
- 可选接入本地 FinR1、Qwen 风险及情感模型

## 工作流程

```mermaid
flowchart LR
    A[用户输入股票名称或代码] --> B[提取公司名称与股票代码]
    B --> C1[基本面 Agent]
    B --> C2[技术面 Agent]
    B --> C3[估值 Agent]
    B --> C4[新闻 Agent]
    C1 --> D[总结 Agent]
    C2 --> D
    C3 --> D
    C4 --> D
    D --> E[投资假设压力测试]
    E --> F[Markdown 分析报告]
```

## 项目结构

```text
Finance_decision/
├── Financial-MCP-Agent/          # 多 Agent 客户端与报告生成程序
│   ├── src/
│   │   ├── agents/               # 各分析 Agent
│   │   ├── tools/                # MCP 客户端与配置
│   │   └── utils/                # 状态、日志和模型适配代码
│   ├── reports/                  # 本地生成的报告，不提交到 Git
│   ├── logs/                     # 本地运行日志，不提交到 Git
│   ├── requirements.txt
│   ├── .env.example
│   └── README_MACOS.md           # macOS 详细运行说明
├── a-share-mcp-is-just-i-need/   # A 股 MCP 数据服务
│   ├── src/tools/                # 行情、财务、新闻等 MCP 工具
│   └── mcp_server.py             # MCP stdio 服务入口
└── README.md
```

## 环境要求

- macOS、Linux 或 Windows
- Python 3.12（当前项目验证环境）
- Conda 或其他 Python 虚拟环境
- 可访问 Baostock 数据服务的网络
- 一个 OpenAI-compatible API Key

## 快速开始

### 1. 克隆并进入项目

```bash
git clone <你的仓库地址>
cd Finance_decision/Financial-MCP-Agent
```

### 2. 创建 Conda 环境

```bash
conda create -n financial-agent python=3.12 -y
conda activate financial-agent
python -m pip install -r requirements.txt
```

如果已经创建了 `niuniu` 环境，也可以直接使用：

```bash
conda activate niuniu
```

### 3. 配置 API

复制环境变量模板：

```bash
cp .env.example .env
chmod 600 .env
```

编辑 `.env`：

```dotenv
OPENAI_COMPATIBLE_API_KEY=你的_API_Key
OPENAI_COMPATIBLE_BASE_URL=你的_API_地址
OPENAI_COMPATIBLE_MODEL=你的模型名称
USE_LOCAL_MODEL=api
```

`.env` 包含真实密钥，已经被 `.gitignore` 忽略，禁止提交到 GitHub。仓库中只提交不含真实密钥的 `.env.example`。

### 4. 验证环境

```bash
python -c "import src.main; print('imports ok')"
python test_extraction.py
python test_mcp_tool_call.py \
  --code sh.600519 \
  --start-date 2024-07-01 \
  --end-date 2024-07-10
```

### 5. 生成股票分析报告

```bash
python -m src.main --command "分析贵州茅台(600519)"
```

也可以不传参数，进入交互输入模式：

```bash
python -m src.main
```

生成结果默认保存在：

```text
Financial-MCP-Agent/reports/
```

详细的 macOS 配置与故障排查请参阅 [README_MACOS.md](Financial-MCP-Agent/README_MACOS.md)。

## 数据与模型

- 行情和财务数据主要来自 Baostock。
- 新闻模块从公开网页检索信息，结果可能存在日期不明、来源质量不一或正文获取失败等情况。
- 大模型负责组织分析和生成报告，不应替代确定性的财务计算或人工核验。
- 未发布的财报、缺失的分红记录或网络故障可能导致部分 Agent 返回不完整结果；报告会尽可能披露这些数据缺口。

## 当前限制

- 技术指标中的部分结论仍可能由大模型根据行情数据推断，并非全部由确定性公式计算。
- 基本面或新闻 Agent 失败时，系统仍可能生成部分报告；使用前应查看报告中的“数据限制与缺失”。
- 新闻检索不能代替交易所公告核查。
- Baostock 数据有固定更新时间，盘后运行时应确认当日数据已经入库。
- 生成报告通常需要数分钟，并会消耗模型 API 额度。

## 安全说明

提交代码前建议执行：

```bash
git status --short
git check-ignore -v Financial-MCP-Agent/.env
git diff --cached
```

请勿提交以下内容：

- `.env`、API Key、访问令牌或私钥
- `Financial-MCP-Agent/logs/` 中的模型交互记录
- 本地生成的 `reports/`
- `.venv/`、`.conda/` 或本地模型权重

如果密钥曾经被提交，即使之后删除文件，也必须立即在服务商后台撤销并重新生成密钥；仅删除最新提交中的文件不能清除 Git 历史。

## 测试

```bash
cd Financial-MCP-Agent
python -m compileall -q src
python test_extraction.py
python -m pip check
```

需要网络和 API 的端到端测试：

```bash
python -m src.main --command "分析远东股份(600869)"
```

## 开源前检查

当前仓库未声明开源许可证。公开发布前请根据你的使用意图添加合适的 `LICENSE`，并确认所引用代码、模型和数据源的许可证允许公开分发。

## 免责声明

本项目及其生成内容仅用于技术演示、学习和研究，不构成证券投资咨询、收益承诺或交易依据。证券市场存在风险，任何投资决策均应由使用者独立判断并自行承担责任。
