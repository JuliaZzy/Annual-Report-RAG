# 上市公司年报 RAG 问答系统

> 基于检索增强生成（RAG）的 A 股上市公司年度报告智能问答系统。LangChain LCEL 串联「公司/年份路由 → pgvector + BM25 混合召回 → RRF → bge-reranker」，覆盖数据获取 → PDF 解析 → 分块 → 向量索引 → 混合检索 → 重排 → 生成 → 评估的全流程。

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![pgvector](https://img.shields.io/badge/PostgreSQL-pgvector-blue)
![LangChain](https://img.shields.io/badge/Framework-LangChain-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 🖥️ 界面预览

![年报 RAG 问答系统 Web 界面](docs/screenshot.png)

---

## ✨ 项目亮点

- **真实数据、真实噪声**：数据来自巨潮资讯网（证监会指定披露平台），5 家公司 × 3 年 = 15 份年报 PDF（约 85 MB），包含扫描件、嵌套财务表格、页眉页脚等真实工程挑战。
- **LangChain 实现**：LCEL 串联「公司/年份路由 → pgvector + BM25 混合召回 → RRF → bge-reranker」，并单独做了优化前后的 RAGAS 对比。
- **混合检索**：向量语义检索 + BM25 关键词检索，用 RRF（Reciprocal Rank Fusion）融合，互补语义理解与精确数字/代码匹配的盲区。
- **可评估**：内置 21 道标准测试题（含"应拒绝"幻觉控制题），RAGAS 四项指标自动评估。
- **对话历史**：网页可恢复历史问答、引用原文、筛选条件和每一轮的检索过程。
- **一键服务化**：FastAPI HTTP 服务 + 教学可视化 Web 页面。

---

## 🏗️ 整体流水线

```
原始 PDF ──▶ 数据获取 ──▶ PDF 解析 ──▶ 文档分块 ──▶ 向量索引 ──▶ 问答流水线 ──▶ 评估
         download    table_parser  split_docs   build_index   rag_chain_lc   evaluation
         (巨潮 API)  (表格+OCR     (正文递归     (pgvector)   (检索→重排→生成) (RAGAS)
                     +章节结构)     切分)
```

问答流水线：

```
用户提问 ─▶ 公司/年份路由 ─▶ 向量检索 ┐
                          └▶ BM25 检索 ┴▶ RRF 融合 ─▶ bge-reranker ─▶ LLM 生成
```

单路检索和融合候选每组各取前 20 条，单个检索目标最多保留 10 个片段。多公司或多年份问题按检索目标分组，例如两家公司各查两年会得到 4 组。每组先取去重后排名最靠前的 2 条，不足时按实际数量保留。其余候选命中表格子项、指标词或同时进入向量与 BM25 的召回列表时，才按排名补入，每组最多 5 条。各组不共享总条数上限。启用重排时，每批最多处理 24 条候选，全部批次都参与排序。

资产负债表的同名子项会按主项目分别检索。例如询问“开发支出、无形资产和存货的数据资源分别是多少”时，系统在目标报告中查找各主项目后面的“其中：数据资源”行，并用报表名称、项目名、子项和余额列改写检索词。匹配行独立补入重排候选，优先保留能覆盖不同主项目的片段，包括金额栏为空的行。未指定口径和时点时优先合并报表的期末余额。改写在本地执行，无需额外的模型调用。

回答提示词要求模型在数据后标注本轮片段编号，如 `[1]` 或 `[1][2]`。用 `npm run dev` 启动的网页可点击编号查看对应原文。未指定报表口径且资料同时支持合并与母公司研发费用时，提示词要求分别列出并引用。编号和口径仍需结合原文核对。

---

## 🧰 技术栈

| 环节 | 实现 |
|------|------|
| PDF 解析 | table_parser v6，PyMuPDF 原生网格和按需区域 OCR |
| 分块 | 正文递归切分 + 每页每张表格独立成块 |
| Embedding | 本地 `BAAI/bge-small-zh-v1.5`（512 维） |
| 存储 | Docker 中的 PostgreSQL 17 + pgvector，保存网页对话、分块、元数据与向量 |
| 检索 | 公司/年份路由 + 向量 + BM25 + RRF + bge-reranker |
| LLM | DashScope `qwen-plus`（temperature=0.1） |
| 服务 | FastAPI + uvicorn |

---

## 🚀 快速开始

### 1. 安装依赖

在项目根目录执行。网页开发环境使用 Node.js 18+，数据库使用 Docker Compose。

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell 使用 .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. 配置数据库和 API Key

首次使用时把 `.env.example` 复制为 `.env`。已有 `.env` 时只补充缺失项，保留原来的密钥。

- 用 `python -c "import secrets; print(secrets.token_hex(24))"` 生成随机密码，填入 `RAG_DB_PASSWORD`。Docker 首次创建数据卷时使用此密码，之后单改配置文件不会修改库内密码。
- 默认地址为 `127.0.0.1:55432`，数据库和用户名均为 `annual_report`。端口如有冲突可设置 `RAG_DB_PORT`。
- 如已有支持 pgvector 的专用 PostgreSQL 库，设置 `RAG_DATABASE_URL` 后可跳过 Compose。数据库账号需有建表权限，并能启用 `vector` 扩展或由管理员预先启用。
- 在 [DashScope 控制台](https://dashscope.console.aliyun.com/) 获取 `DASHSCOPE_API_KEY` 用于生成回答。仅做离线解析、上传和检索时可留空。

```bash
docker compose up -d --wait postgres
```

### 3. 初始化向量库

仓库有 15 份原始年报 PDF 和 `data/parsed_tables_v6/` 解析结果。若信任本地 FAISS 文件，可以一次性导入旧向量，省去重新解析和向量化的时间。**首次导入要在网页确认上传之前执行**，迁移命令遇到已有分块的库会跳过，避免覆盖。

```bash
python -m src_langchain.migrate_faiss
python src_langchain/download_model.py   # 下载本地查询模型，已下载可跳过
```

导入只读取 `vectorstore/faiss_lc_v6/` 和 `vectorstore/web_uploads/document-regions-v6/` 中的有效快照，同名时上传版本优先。原文件保留作备份。旧版目录和备份不混入当前语料库。正常启动、问答、上传、重建和评估均通过 PostgreSQL 读写，运行期间无需本地 FAISS 文件。

全库向量检索使用 HNSW 近似近邻索引。指定公司、年份或文件时，数据库先筛选再精确计算距离。界面沿用平方 L2 距离。BM25 和报表行匹配所需的文本从数据库载入内存，首次查询时构建 BM25。

首次检索时，若本地没有 `BAAI/bge-reranker-base`，命令行程序会联网下载重排模型。

#### 从解析结果重新构建

如果没有可信旧索引，或需要更新内置年报，可用下列流程。批量建库在事务内替换当前版本的内置分块，保留已确认的网页上传和历史对话。

网页上传和批量解析统一使用 `table_parser`，支持原生网格、区域 OCR、定点复核和跨页表头继承。已有完整解析结果时可以直接执行建库命令。详见[表格解析与建库说明](src_langchain/table_parser/README.md)。

```bash
python src_langchain/download_reports.py  # 下载 15 份年报 PDF → data/raw_pdf/
python src_langchain/download_model.py    # 下载 BGE 模型 → models/
python -m src_langchain.table_parser.run  # 按需调用百炼，添加 --offline 可仅在本地解析
python src_langchain/build_index_lc.py    # 根据校验通过的 v6 解析结果建库
```

### 4. 提问

```bash
python src_langchain/rag_chain_lc.py
python src_langchain/rag_chain_lc.py --query "贵州茅台2023年营业收入是多少" --with-sources
```

输出示例：

```
问题：贵州茅台2023年营业收入是多少
贵州茅台2023年营业收入为人民币14,769,360.50万元[2]。
── 来源 ──
  [2] 600519 2023年报 · 第十节 > 三、关键审计事项 · 第56页
```

### 5. 启动网页演示

准备好数据库和模型后，在项目根目录运行 `npm run dev`。命令会启动并等待本项目的 PostgreSQL 就绪（设置 `RAG_DATABASE_URL` 时跳过），使用 `.venv` 启动 FastAPI，然后自动打开 [年报问答](http://127.0.0.1:8010/)。修改 Python 文件时服务会自动重载，修改前端文件后刷新浏览器即可。按 `Ctrl+C` 停止网页服务，数据库继续运行。

安装 VS Code 的 Python 扩展后，打开本项目的新终端会自动激活 `.venv`。

也可以直接启动同一套服务：

```bash
uvicorn src_langchain.serve:app --host 127.0.0.1 --port 8010
# 或：cd src_langchain && uvicorn serve:app --host 0.0.0.0 --port 8000
```

网页显示数据库中已入库的年报，空库也可以直接上传。首次提问会初始化 BGE 和 BM25。配置 `DASHSCOPE_API_KEY` 后即可生成回答。未配置时仍可上传、向量化和查看检索结果。若本地已有 `models/bge-reranker-base/`，网页会启用重排。

- **对话问答** 支持追问、公司和年份筛选。展开左侧公司文件夹可限定到一份年报，点击引用可查看原文。
- **检索过程** 可查看每组实际检索词、向量距离和 BM25 分数。“RRF 融合”展示去重、补充后实际送去重排的候选，标出命中的主项目和子项。“模型上下文”展示最终保留的片段。
- **上传年报** 支持单个 50 MB 以内的 PDF。点击或拖入文件后自动解析，正文按 500 字分块、重叠 50 字。每页识别出的每张表格独立成块，保留全部行和原始页码。可按正文、表格或关键词筛选，展开查看完整内容。点击「确认并向量化」后，分块、元数据和 512 维向量一起写入 PostgreSQL。相同文件重复确认会去重，解析结果变化时会更新。所有浏览器共享该年报库。

网页默认在本地解析。扫描件或需要额外识别的页面可在选择文件前勾选在线识别。该功能需要配置 `DASHSCOPE_API_KEY`，会按需将页面或区域发送到百炼，可能产生费用。预览会提示待复核的页码，只展示和索引通过校验的内容。预览在服务端保留一小时，请使用单进程启动。

批量建库和上传时，系统从报告中的证券信息、报告标题或报告期定义补齐元数据。缺少股票代码时，可使用唯一明确的简称检索。报告内没有证券信息时才尝试从格式明确的报告文件名取简称，不猜测股票代码和年份。

表格以单页内的 `table_id` 为单位。同页多表分别保留，跨页续表分别引用各自页码。同表中途切换列头时，后续行使用新列名。BM25、表格行匹配和送入生成模型的资料使用整块内容。BGE 向量模型和重排器各有 512 token 的输入窗口，长表尾部可能不参与神经模型打分。没有重复列头的续页仍可能被解析器误判，请在上传预览中核对列名。

### 6. 对话历史与 API

[接口文档](http://127.0.0.1:8010/docs) 提供 `/query`、`/query/debug`、`/reports/preview` 和 `/reports/{preview_id}/index` 等接口。

- 网页刷新后恢复所选对话，新标签页默认打开最近的对话。历史记录按浏览器的一年期 HttpOnly Cookie 隔离。清除 Cookie、更换浏览器或切换主机名后，页面将无法访问原来的对话。此机制适用于本地使用，没有提供账号登录或跨设备同步。
- 首问不带 `conversation_id`，从响应获取 ID。续问带同一 Cookie 和该 ID，服务端按顺序取最近四轮成功回答用于追问。用 `GET /conversations` 获取列表，用 `GET /conversations/{id}` 回看每轮的原文引用和检索记录。
- 命令行和评估只使用共享向量库，不写网页对话。

```bash
jar=$(mktemp)
curl -c "$jar" http://127.0.0.1:8010/query \
  -H "Content-Type: application/json" \
  -d '{"question": "贵州茅台2023年营业收入是多少"}'
curl -b "$jar" http://127.0.0.1:8010/conversations
```

### 7. 数据保留与测试

Compose 把数据放在命名卷 `postgres_data`。用 `docker compose stop postgres` 停库，重新执行 `docker compose up -d --wait postgres` 即可恢复。**`docker compose down -v` 会删除数据卷及其中的对话和索引。** 备份含对话和上传文本，应放在受保护的目录中。

```bash
# 备份到用户目录（macOS / Linux）
docker compose exec -T postgres pg_dump -U annual_report -d annual_report -Fc > "$HOME/annual_report-$(date +%Y%m%d-%H%M%S).dump"

# 包括 PostgreSQL 集成测试，每个测试创建并清理独立 schema，不调用在线模型
RAG_TEST_DB=1 python -m unittest discover -s tests
node --test tests/*.test.mjs
```

---

## 📊 评估

表格解析可单独离线评测，使用原始年报样页核对数字、列头与表格上下文。参见 [评测规则及修复前后结果](evaluation/table_benchmark.md)。

```bash
python evaluation/evaluate_tables.py
python evaluation/evaluate_tables.py --holdout
```

内置 21 道标准题（`evaluation/questions.json`），RAGAS 四项指标自动评估：

```bash
python evaluation/evaluate.py
```

LangChain 版在同一套裁判（DashScope `qwen-plus`）下做了检索优化前后对比。优化前是单路向量 top-4；优化后是公司/年份路由 + BM25/向量 RRF + `bge-reranker-base`。

| 指标 | 优化前 | 优化后 |
|------|:------:|:------:|
| Faithfulness（忠实度） | 0.606 | **0.657** |
| Answer Relevancy（答案相关性） | 0.514 | **0.820** |
| Context Precision（上下文精确率） | 0.106 | **0.479** |
| Context Recall（上下文召回率） | 0.245 | **0.539** |

事实题、精确数字题、跨文档比较题的拒答率从 40% / 40% / 75% 降到 0。股价、个人财富、未披露的未来分红计划仍然拒绝回答。

结果文件：

- 优化前：`evaluation/results/langchain_20261211_191321.json`
- 优化后：`evaluation/results/langchain_20261211_204607.json`

> 这轮历史评测每题选取 4–6 个片段，包含页眉、附注和关联交易等噪声。表格中的本年列和上年列有时落在同一段，精确数字题仍会偶尔取错列。

---

## 📁 目录结构

```
rag_annual_report/
├── src_langchain/            # LangChain 实现（本地 BGE + DashScope LLM）
│   ├── download_reports.py   # 巨潮 API 下载 PDF
│   ├── download_model.py     # BGE 模型下载
│   ├── build_index_lc.py     # 解析结果 → pgvector
│   ├── db.py / schema.sql    # PostgreSQL 连接及表定义
│   ├── vector_store.py       # 向量检索与事务写入
│   ├── conversations.py      # 会话与问答历史
│   ├── migrate_faiss.py      # 手动迁移可信的本地旧索引
│   ├── rag_chain_lc.py       # LCEL RAG 链
│   ├── serve.py              # FastAPI HTTP 服务
│   ├── web_reports.py        # PDF 预览与确认入库
│   ├── table_parser/         # 表格解析
│   └── static/               # 问答、检索过程与分块预览
├── evaluation/
│   ├── questions.json        # 21 道标准测试题 + ground truth
│   ├── evaluate.py           # RAGAS 四项指标评估
│   └── results/              # 评估结果（JSON/CSV）
├── data/         # 原始 PDF、清单及解析结果
├── compose.yaml  # PostgreSQL + pgvector 与持久卷
├── vectorstore/  # 仅用于迁移的历史 FAISS 快照
├── models/       # (gitignored) 本地 BGE 模型
└── requirements.txt
```

---

## 📝 说明

- 数据来自巨潮资讯网（`cninfo.com.cn`）公开披露信息，仅用于学习研究。
- 本项目为 RAG 技术教学 / 作品集用途，非投资建议。

## License

MIT
