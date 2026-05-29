# Murder Mystery Agent

一个基于 **LangGraph** 构建的 AI Agent 谋杀之谜调查游戏。通过与 LLM 驱动的 NPC 互动，审问嫌疑人，收集线索，最终指认真凶。

这是一个用于学习和理解 AI Agent 工作流的简单项目。

## 功能特性

- **LLM 生成角色与故事** — 每次游戏由 AI 动态生成全新的角色阵容和谋杀案故事
- **交互式调查** — 与每位嫌疑人进行自由对话，询问他们的不在场证明、动机和线索
- **Sherlock AI 助手** — 可让 AI 扮演的夏洛克·福尔摩斯帮你提问，或自己直接提问
- **Rich 终端 UI** — 使用 Rich 库打造的格式化面板、表格和样式化对话界面
- **完整游戏循环** — 调查角色 → 收集线索 → 指认凶手，有限次猜测机会

## 项目结构

```
Murder_Mystery/
├── Murder_Mystery_Agent/
│   └── murder_mystery_agent_langgraph.py   # 主程序（~1200行）
├── requirements.txt                         # Python 依赖
├── .env.example                             # 环境变量模板
├── .gitignore
└── README.md
```

核心文件 `murder_mystery_agent_langgraph.py` 包含：

| 模块 | 说明 |
|------|------|
| `Character` / `NPC` / `StoryDetails` | Pydantic 数据模型，定义角色和故事结构 |
| `ConversationState` / `GenerateGameState` | LangGraph 状态定义 |
| `create_characters` | LLM 生成角色（含凶手、受害者、嫌疑人） |
| `create_story` | LLM 生成谋杀案详情（现场、凶器、线索等） |
| `narrator` | 华生医生旁白，介绍案发现场 |
| `conversation` (子图) | 与 NPC 的对话循环（介绍 → 提问 → 回答） |
| `sherlock` | 选择要调查的角色 |
| `guesser` | 最终指认凶手阶段 |
| UI 辅助函数 | Rich 终端样式化输出（表格、面板、提示等） |

### LangGraph 工作流

```
START → 生成角色 → 生成故事 → 旁白介绍 → [选择角色]
                                                    ├─ 选角色 → 对话子图 ↺
                                                    └─ 指认凶手 → 胜利/失败 → END
```

## 环境要求

- Python 3.10+
- [DeepSeek API Key](https://platform.deepseek.com/)（通过 OpenAI 兼容接口调用）

## 安装依赖

```bash
# 克隆项目
git clone <your-repo-url>
cd Murder_Mystery

# 创建虚拟环境（推荐）
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# 安装依赖
pip install -r requirements.txt
```

## 配置

**必须创建 `.env` 文件**，在项目根目录下创建 `.env` 并填入你的 DeepSeek API Key：

```
DEEPSEEK_API_KEY=sk-your-deepseek-api-key
```

可以参考 `.env.example` 模板。如果不创建 `.env` 文件，程序会在运行时通过交互式输入提示你输入 API Key。

## 运行

```bash
python Murder_Mystery_Agent/murder_mystery_agent_langgraph.py
```

建议在 Jupyter Notebook 或 IPython 环境中运行以获得最佳显示效果。如果在纯终端中运行，`IPython.display` 部分的功能会降级。

## 游戏流程

1. 程序自动生成一组角色（含凶手、受害者、嫌疑人）和完整的谋杀案故事
2. 华生医生以旁白形式介绍案发现场
3. 你选择一名嫌疑人进行审问
4. 在对话中你可以：
   - 让 Sherlock AI 帮你提问
   - 自己输入问题
   - 输入 `EXIT` 结束当前对话
5. 审问完所有角色后，选择指认凶手
6. 你有 **3 次**猜测机会，猜对获胜，用完则失败

## 注意事项

- **务必配置 `.env` 文件**，否则每次运行都需要手动输入 API Key
- `.env` 文件应放在项目根目录，且**不要提交到 Git**（已在 `.gitignore` 中忽略）
- 默认使用 `deepseek-chat` 模型，可通过修改 `llm` 变量切换其他兼容 OpenAI 接口的模型
- 本项目的对话子图设置了 `recursion_limit: 50`，每次与角色的对话最多 50 轮

## License

MIT
