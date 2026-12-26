# 上市公司年报 RAG 问答系统

> 基于检索增强生成（RAG）的 A 股上市公司年度报告智能问答系统。LangChain LCEL 串联「公司/年份路由 → FAISS + BM25 混合召回 → RRF → bge-reranker」，覆盖数据获取 → PDF 解析 → 分块 → 向量索引 → 混合检索 → 重排 → 生成 → 评估的全流程。

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![FAISS](https://img.shields.io/badge/VectorStore-FAISS-orange)
![LangChain](https://img.shields.io/badge/Framework-LangChain-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 🖥️ 界面预览

![年报 RAG 问答系统 Web 界面](docs/screenshot.png)

---

## ✨ 项目亮点

- **真实数据、真实噪声**：数据来自巨潮资讯网（证监会指定披露平台），5 家公司 × 3 年 = 15 份年报 PDF（约 85 MB），包含扫描件、嵌套财务表格、页眉页脚等真实工程挑战。
- **LangChain 实现**：LCEL 串联「公司/年份路由 → FAISS + BM25 混合召回 → RRF → bge-reranker」，并单独做了优化前后的 RAGAS 对比。
- **混合检索**：向量语义检索 + BM25 关键词检索，用 RRF（Reciprocal Rank Fusion）融合，互补语义理解与精确数字/代码匹配的盲区。
- **可评估**：内置 21 道标准测试题（含"应拒绝"幻觉控制题），RAGAS 四项指标自动评估。
- **一键服务化**：FastAPI HTTP 服务 + 教学可视化 Web 页面。

---

## 🏗️ 整体流水线

```
原始 PDF ──▶ 数据获取 ──▶ PDF 解析 ──▶ 文档分块 ──▶ 向量索引 ──▶ 问答流水线 ──▶ 评估
         download    table_parser  split_docs   build_index   rag_chain_lc   evaluation
         (巨潮 API)  (表格+OCR     (正文递归     (FAISS)      (检索→重排→生成) (RAGAS)
                     +章节结构)     切分)
```

问答流水线：

```
用户提问 ─▶ 公司/年份路由 ─▶ 向量检索 ┐
                          └▶ BM25 检索 ┴▶ RRF 融合 ─▶ bge-reranker ─▶ LLM 生成
```

---

## 🧰 技术栈

| 环节 | 实现 |
|------|------|
| PDF 解析 | PyMuPDF 原生网格 + 按区域 OCR / DeepDOC |
| 分块 | 正文递归切分 + 表格按行组分块 |
| Embedding | 本地 `BAAI/bge-small-zh-v1.5`（512 维） |
| 向量库 | FAISS（LangChain 封装） |
| 检索 | 公司/年份路由 + 向量 + BM25 + RRF + bge-reranker |
| LLM | DashScope `qwen-plus`（temperature=0.1） |
| 服务 | FastAPI + uvicorn |

---

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API Key

```bash
# 方式一：复制示例文件后填入真实 key
cp .env.example .env

# 方式二：直接设置环境变量
# Windows
set DASHSCOPE_API_KEY=sk-xxxxxxxx
# Linux / macOS
export DASHSCOPE_API_KEY=sk-xxxxxxxx
```

> DashScope 控制台：https://dashscope.console.aliyun.com/ · 接口兼容 OpenAI 格式，也可替换为 DeepSeek / Ollama。

### 3. 使用现成数据与索引

仓库已包含 15 份原始年报 PDF、解析结果，以及 `vectorstore/faiss_lc/` 和 `vectorstore/faiss_lc_v6/` 中配套的 LangChain 索引。使用时无需重新下载年报、解析 PDF 或构建索引。默认优先使用新版索引。

模型权重 `models/` 未上传。安装依赖、配置 API Key 后，先准备与索引一致的 embedding 模型，再直接提问：

```bash
python src_langchain/download_model.py   # 下载 BAAI/bge-small-zh-v1.5
python src_langchain/rag_chain_lc.py     # 加载仓库内现成索引
```

首次检索时，若本地没有 `BAAI/bge-reranker-base`，程序会自动下载重排模型，需要联网；使用现成索引不需要下载 DeepDOC 解析模型。

以下步骤用于重新构建。

新版 PDF 解析支持原生网格、区域 OCR、定点复核和跨页表头继承。见 [表格解析与建库说明](src_langchain/table_parser/README.md)。默认优先使用新版解析目录和新版索引。仅使用原有 DeepDOC 时可显式指定 `--parser deepdoc`。

```bash
python src_langchain/download_reports.py  # 下载 15 份年报 PDF → data/raw_pdf/
python src_langchain/download_model.py    # 下载 BGE 模型 → models/
python src_langchain/build_index_lc.py    # 根据已有解析目录选择建库方式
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

首次使用时，在项目根目录创建 `.venv`，安装依赖并下载 BGE 模型。已准备好环境和模型时可跳过这一步。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src_langchain/download_model.py
```

日常启动只需在项目根目录运行 `npm run dev`（Node.js 18+）。命令会直接使用 `.venv` 启动 FastAPI，服务就绪后自动打开 [年报问答](http://127.0.0.1:8010/)。修改 Python 文件时服务会自动重载，修改前端文件后刷新浏览器即可。按 `Ctrl+C` 停止服务。

安装 VS Code 的 Python 扩展后，打开本项目的新终端会自动激活 `.venv`。

也可以启动独立的 LangChain 服务及其页面：

```bash
cd src_langchain && uvicorn serve:app --host 0.0.0.0 --port 8000
# 浏览器打开 http://localhost:8000；API 文档位于 http://localhost:8000/docs
```

网页加载仓库自带的 15 份年报索引。首次提问会初始化 BGE 和 BM25。配置 `DASHSCOPE_API_KEY` 后即可生成回答。未配置时仍可上传、向量化和查看检索结果。若本地已有 `models/bge-reranker-base/`，网页会启用重排。

- **对话问答** 支持追问、公司和年份筛选。展开左侧公司文件夹可限定到一份年报，点击引用可查看原文。
- **检索过程** 可按问题和检索目标查看向量距离、BM25 分数、RRF 排名、模型上下文和回答。
- **上传年报** 支持单个 50 MB 以内的 PDF。点击或拖入文件后自动解析，正文按 500 字分块、重叠 50 字。可按正文、表格或关键词筛选，展开查看完整内容。点击「确认并向量化」后，分块写入 `vectorstore/web_uploads/`，重启后仍可检索。

上传时优先使用 `models/deepdoc/` 中的完整权重，缺少权重时使用 PyMuPDF 提取文本和表格。扫描件需要 DeepDOC。预览在服务端保留一小时，请使用单进程启动。

[接口文档](http://127.0.0.1:8010/docs) 提供 `/query`、`/query/debug`、`/reports/preview` 和 `/reports/{preview_id}/index` 等接口。

```bash
curl -X POST http://127.0.0.1:8010/query \
  -H "Content-Type: application/json" \
  -d '{"question": "贵州茅台2023年营业收入是多少"}'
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

> 财报表格被按页切开后，本年列和上年列会落在同一段里，精确数字题仍会偶尔取错列。上下文精确率不到 0.5，主要是因为送进模型的 4–6 个片段里仍有页眉、附注和关联交易噪声。

---

## 📁 目录结构

```
rag_annual_report/
├── src/                      # 网页演示服务
│   ├── serve.py              # FastAPI HTTP 服务
│   ├── web_reports.py        # PDF 预览与确认入库
│   └── static/               # 问答、检索过程与分块预览
├── src_langchain/            # LangChain 版（本地 BGE + DashScope LLM）
│   ├── download_reports.py   # 巨潮 API 下载 PDF
│   ├── download_model.py     # BGE 模型下载
│   ├── build_index_lc.py     # PDF → FAISS（LangChain 链路）
│   ├── rag_chain_lc.py       # LCEL RAG 链
│   ├── serve.py              # 独立的 LangChain HTTP 服务
│   ├── table_parser/         # 表格解析
│   └── static/index.html     # 独立的 Web 页面
├── evaluation/
│   ├── questions.json        # 21 道标准测试题 + ground truth
│   ├── evaluate.py           # RAGAS 四项指标评估
│   └── results/              # 评估结果（JSON/CSV）
├── data/         # 原始 PDF、清单及解析结果
├── vectorstore/  # 已构建的 LangChain FAISS 索引及配套文档
├── models/       # (gitignored) 本地 BGE 模型
└── requirements.txt
```

---

## 📝 说明

- 数据来自巨潮资讯网（`cninfo.com.cn`）公开披露信息，仅用于学习研究。
- 本项目为 RAG 技术教学 / 作品集用途，非投资建议。

## License

MIT
