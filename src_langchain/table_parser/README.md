# PDF 表格解析 v6

从仓库根目录执行以下命令。默认解析目录为 `data/parsed_tables_v6`。在线模式需要配置 DASHSCOPE_API_KEY，会按需调用 OCR、版面及复核模型。加 `--offline` 可只阅读本地内容。未能解析的区域会标记为 `needs_review`。

```powershell
python -m src_langchain.table_parser.run
python src_langchain/build_index_lc.py
python src_langchain/rag_chain_lc.py --with-sources
```

`--files` 可指定 PDF 或目录，`--only` 可指定逗号分隔的文件名，`--no-escalation` 关闭视觉复核，`--fresh` 强制忽略检查点。自定义输出目录用 `--out-dir`，建库时通过 `--parsed-dir` 指向同一目录。

建库会对照 `data/raw_pdf` 中每份 PDF 检查解析版本、文件指纹和处理进度。缺失、旧版、已换源或预算耗尽的结果会阻止建库。处理完成但有告警的文档仅索引通过检查的表和正文，并输出警告。批量建库之前应先检查 `run_report.json` 和表格预览 `preview.html`。

建库和问答共用 PostgreSQL + pgvector。请按[项目说明](../../README.md)配置数据库，在项目根目录执行 `docker compose up -d --wait postgres`，或通过 `RAG_DATABASE_URL` 连接已有库。批量建库只替换当前解析版本的内置报告，保留网页已确认的上传和对话历史。

网页上传和批量处理都通过 `pipeline.extract` 提取网格与正文，再通过 `documents.documents` 生成可检索分块。网页默认离线，勾选在线识别后允许按需调用百炼。预览接口 `POST /reports/preview` 接受表单字段 `file` 和可选的 `online=true`，返回的 `review_pages` 列出存在告警或待复核区域的页码。

## 解析结果

每份文件的 `sources/<文件名>/extraction.json` 保存以下信息。

- `pages` 记录文字覆盖、图片、分流依据、区域边界、执行阶段和检查项。
- `blocks` 保留原文。发生覆盖时 `body_text` 仅包含表外及未由 OCR 替代的文字，`covered_by_regions` 给出区域编号。
- `tables` 保留分页片段、原始文字 raw_text、单元格锚点及跨度。表题、章节、口径、币种、单位、附注、表头范围及多层列路径附有 context_evidence。证据不足时允许缺失。
- `logical_table_id` 将相邻续表关联，`continued_from` 记录上一片段。每个通过校验且有数据行的单页物理表（`table_id`）生成一个 Document。同页的多张表、不同页的续表分别保留。表内切换列头时，逐行应用当前列名并将切换信息记录到 `header_sections`。仅正文按约 500 字切分。解析页码从 1 开始，LangChain 元数据 page 从 0 开始。
- `checks` 和 `alerts` 记录结构和数字告警。程序不根据算术结果改数。parsed 表示当前启用的检查没有未决问题，仍可能漏表或错读。

## 恢复与配置

| 环境变量 | 默认值 | 作用 |
| --- | --- | --- |
| TABLE_SEMANTIC_CHECKS | 1 | 设为 0 关闭数字和同口径冲突检查 |
| REVIEW_MAX_PATCH_CELLS | 24 | 每批允许修补的锚点上限 |
| TABLE_SPLIT_ATTEMPTS | 2 | 截断后依次尝试 2、4 段，最大 3 轮可尝试 8 段 |
| DOCUMENT_MAX_REVIEW_REQUESTS | 20 | 每份文档的复核请求上限 |
| DOCUMENT_MAX_REQUESTS | 200 | 每份文档的请求总上限 |

长表根据横线或空白带切段，重复顶部表头和相邻重叠行。仅当列数、表头、重叠内容及网格校验通过时拼接。无法确认的片段保留待复核状态。重复运行时复用已验证结果和已知 OCR 截断记录。源文件、实现、模型、关键输出上限或模式变化会使相关缓存失效。

离线回归测试可在仓库根目录运行 `python -m unittest discover -s tests -v`。
