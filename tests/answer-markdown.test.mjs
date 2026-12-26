import assert from 'node:assert/strict'
import test from 'node:test'
import { renderAnswerMarkdown } from '../src_langchain/static/answer-markdown.mjs'

test('年报回答中的标题、分隔线、表格、加粗和引用能混排', () => {
  const html = renderAnswerMarkdown(`---

### ✅ 最终答案（参考资料 [1]）

| 项目 | 金额（元） | 说明 |
|---|---:|---|
| **无形资产中的数据资源** | **28,206,271.08** | 第162页[1][2] |
| 存货 | 未披露 | 见附注<br>无数据[0][3] |

> 注：仅指期末余额。`, 2)

  assert.match(html, /<hr>/)
  assert.match(html, /<h3>✅ 最终答案.*data-source="1".*<\/h3>/)
  assert.match(html, /<table>\s*<thead>.*<th>项目<\/th>.*<tbody>/s)
  assert.match(html, /<strong>28,206,271\.08<\/strong>/)
  const citations = [...html.matchAll(/<button [^>]*data-source="(\d+)"[^>]*>(.*?)<\/button>/g)]
  assert.deepEqual(citations.map(match => match.slice(1)), [['1', '[1]'], ['1', '[1]'], ['2', '[2]']])
  assert.match(html, /见附注<br>无数据\[0\]\[3\]/)
  assert.match(html, /<blockquote>\s*<p>注：仅指期末余额。<\/p>/)
})

test('中文标点紧挨正文时仍可加粗，保留代码原文', () => {
  const html = renderAnswerMarkdown('**注：**按**“合并”**口径列示，增幅在**10%**以上。\n`**注：**示例`')
  assert.match(html, /<strong>注：<\/strong>按<strong>“合并”<\/strong>口径列示，增幅在<strong>10%<\/strong>以上。<br>/)
  assert.match(html, /<code>\*\*注：\*\*示例<\/code>/)
})

test('代码和链接里的编号保持原样，链接后的编号仍可点击', () => {
  const html = renderAnswerMarkdown('`[1]` [原文[1]](https://example.org) [1]\n\n```\n[1]\n```', 1)
  assert.match(html, /<code>\[1\]<\/code>/)
  assert.match(html, /<pre><code>\[1\]\s*<\/code><\/pre>/)
  assert.match(html, /<a [^>]*>原文\[1\]<\/a> <button [^>]*data-source="1"/)
})

test('回答中的 HTML、危险链接和远程图片不会生成可执行或自动加载的元素', () => {
  const html = renderAnswerMarkdown(`<script>alert(1)</script>
<img src=x onerror=alert(1)>
[链接](javascript:alert(1))
![年报图](https://example.org/report.png)`, 1)

  assert.doesNotMatch(html, /<(?:script|img|a)\b/i)
  assert.match(html, /&lt;script&gt;/)
  assert.match(html, /年报图/)
})
