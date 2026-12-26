# 上市公司年报 RAG 问答系统

> 基于检索增强生成（RAG）的 A 股上市公司年度报告智能问答系统，提供**原生实现**与 **LangChain 实现**两套完整管线，覆盖数据获取 → PDF 解析 → 分块 → 向量索引 → 混合检索 → 重排 → 生成 → 评估的全流程。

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
- **两套实现对照**：
  - **原生版**（`src/`）—— 企业级生产参考，手动控制每个环节，**向量检索 + BM25 + RRF 融合 + CrossEncoder 重排**，约 700 行。
  - **LangChain 版**（`src_langchain/`）—— 同一套语料上的框架实现。LCEL 串联「公司/年份路由 → FAISS + BM25 混合召回 → RRF → bge-reranker」，用来和原生版对照，也单独做了优化前后的 RAGAS 对比。
- **混合检索**：向量语义检索 + BM25 关键词检索，用 RRF（Reciprocal Rank Fusion）融合，互补语义理解与精确数字/代码匹配的盲区。
- **可评估、可消融**：内置 20 道标准测试题（含"应拒绝"幻觉控制题），RAGAS 四项指标自动评估，支持「分块策略 × 检索方式」9 种组合的消融实验。
- **一键服务化**：FastAPI HTTP 服务 + 教学可视化 Web 页面。

---

## 🏗️ 整体流水线

```
原始 PDF ──▶ 数据获取 ──▶ PDF 解析 ──▶ 文档分块 ──▶ 向量索引 ──▶ 问答流水线 ──▶ 评估
         download    parse_pdf   chunk_docs   build_index   rag_pipeline   evaluation
         (巨潮 API)  (表格+OCR    (三种策略)   (FAISS)      (检索→重排→生成) (RAGAS+消融)
                     +章节结构)
```

问答流水线（原生版）：

```
用户提问 ─▶ [可选] 查询改写 ─▶ 向量检索(top-10) ┐
                          └▶ BM25 检索(top-10) ┴▶ RRF 融合 ─▶ [可选] Rerank ─▶ top-4 ─▶ LLM 生成
```

---

## 🧰 技术栈

| 环节 | 原生版 | LangChain 版 |
|------|--------|--------------|
| PDF 解析 | pdfplumber + PyMuPDF + pytesseract | DeepDOC，网页也支持 PyMuPDF |
| 分块 | 自实现三策略（fixed / semantic / hierarchical） | RecursiveCharacterTextSplitter |
| Embedding | DashScope `text-embedding-v3`（API，1024 维） | 本地 `BAAI/bge-small-zh-v1.5`（512 维） |
| 向量库 | FAISS `IndexFlatIP` | FAISS（LangChain 封装） |
| 检索 | 向量 + BM25 + RRF + CrossEncoder Rerank | 向量 + BM25 + RRF + 可选重排 |
| LLM | DashScope `qwen-plus`（temperature=0.1） | 同左 |
| 服务 | 命令行 | FastAPI + uvicorn |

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

仓库已包含 15 份原始年报 PDF、DeepDOC 解析结果，以及 `vectorstore/faiss_lc/` 中配套的 LangChain 索引，合计约 153 MiB。使用 LangChain 版时无需重新下载年报、解析 PDF 或构建索引。该索引对应 2026-12-15 表格行整理后的版本，评测结果见 `evaluation/results/langchain_20261215_010623.json`。

模型权重 `models/` 未上传。安装依赖、配置 API Key 后，先准备与索引一致的 embedding 模型，再直接提问：

```bash
python src_langchain/download_model.py   # 下载 BAAI/bge-small-zh-v1.5
python src_langchain/rag_chain_lc.py     # 加载仓库内现成索引
```

首次检索时，若本地没有 `BAAI/bge-reranker-base`，程序会自动下载重排模型，需要联网；使用现成索引不需要下载 DeepDOC 解析模型。

以下步骤用于重新构建；原生版的解析、分块和索引未包含在仓库内，使用原生版时仍需生成。

**原生版（DashScope API）：**

```bash
python src/download_reports.py     # 下载 15 份年报 PDF → data/raw_pdf/
python src/parse_pdf.py            # 解析为结构化 JSON → data/parsed/
python src/chunk_documents.py      # 分块（默认 semantic）→ data/chunks/
python src/build_index.py          # 构建 FAISS 向量索引 → vectorstore/  (约 0.35 元 / 5~10 分钟)
```

**LangChain 版（本地 BGE，全程免费离线）：**

```bash
python src_langchain/download_model.py   # 下载 BGE 模型 → models/
python src_langchain/build_index_lc.py   # 构建索引 → vectorstore/faiss_lc/
```

### 4. 提问

```bash
# 原生版 —— 交互式 / 单次查询 / 带过滤
python src/rag_pipeline.py
python src/rag_pipeline.py --query "贵州茅台2023年营业收入是多少"
python src/rag_pipeline.py --query "营业收入" --stock 600519 --year 2023

# LangChain 版
python src_langchain/rag_chain_lc.py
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

内置 20 道标准题（`evaluation/questions.json`），RAGAS 四项指标自动评估：

```bash
python evaluation/evaluate.py --pipeline both   # 原生版 vs LangChain 版对比
```

LangChain 版在同一套裁判（DashScope `qwen-plus`）下做了检索优化前后对比，题集仍是这 20 题。优化前是单路向量 top-4；优化后是公司/年份路由 + BM25/向量 RRF + `bge-reranker-base`。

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

消融实验（分块策略 × 检索方式，`Hit Rate` / `MRR`，不依赖 LLM）：

```bash
python evaluation/compare_strategies.py --strategies semantic,hierarchical --modes vector_only,bm25_only,hybrid
```

---

## 📁 目录结构

```
rag_annual_report/
├── src/                      # 原生版（DashScope API）
│   ├── download_reports.py   # 巨潮 API 下载 PDF
│   ├── parse_pdf.py          # PDF → 结构化 JSON blocks
│   ├── chunk_documents.py    # blocks → chunks（三种策略）
│   ├── build_index.py        # chunks → FAISS 向量索引
│   ├── rag_pipeline.py       # 问答流水线（BM25+向量+RRF+Rerank+LLM）
│   ├── serve.py              # FastAPI HTTP 服务，复用 LangChain 检索
│   ├── web_reports.py        # PDF 预览与确认入库
│   └── static/               # 问答、检索过程与分块预览
├── src_langchain/            # LangChain 版（本地 BGE + DashScope LLM）
│   ├── download_model.py     # BGE 模型下载
│   ├── build_index_lc.py     # PDF → FAISS（LangChain 链路）
│   └── rag_chain_lc.py       # LCEL RAG 链
├── evaluation/
│   ├── questions.json        # 20 道标准测试题 + ground truth
│   ├── evaluate.py           # RAGAS 四项指标评估
│   ├── compare_strategies.py # 消融实验
│   └── results/              # 评估结果（JSON/CSV）
├── data/         # 原始 PDF、清单及 DeepDOC 解析结果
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
