import { renderAnswerMarkdown } from './answer-markdown.mjs'

const $ = id => document.getElementById(id)
const icon = name => `<svg aria-hidden="true"><use href="/static/icons.svg#${name}"/></svg>`
const esc = value => String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')
const option = (value, label) => new Option(label, value)

async function request(url, options) {
  const response = await fetch(url, options)
  if (!response.ok) {
    const data = await response.json().catch(() => ({}))
    throw new Error(typeof data.detail === 'string' ? data.detail : `请求失败 (${response.status})`)
  }
  return response.json()
}

let chats = []
let conversationId
let chat = []
let reports = []
let filename = ''
let pending = false

function showTab(name) {
  for (const tab of ['chat', 'trace']) {
    $(tab).hidden = tab !== name
    $(tab + '-tab').setAttribute('aria-selected', tab === name)
  }
  if (name === 'trace') showTrace(chat.length - 1)
}

$('chat-tab').onclick = $('back-to-chat').onclick = () => showTab('chat')
$('trace-tab').onclick = () => showTab('trace')

function sidebar(open) {
  $('sidebar').classList.toggle('open', open)
  $('backdrop').hidden = !open
  $('menu').setAttribute('aria-expanded', open)
}
$('menu').onclick = () => sidebar($('backdrop').hidden)
$('backdrop').onclick = () => sidebar(false)

function setScope(file = '', code = '', year = '') {
  filename = file
  $('scope').hidden = !file
  $('filename').textContent = file
  $('filters').hidden = !!file
  // 年报库暂时不可用或已更新时，续问仍沿用原筛选条件。
  for (const [select, value] of [[$('company'), code], [$('year'), year]]) {
    select.value = value
    if (value && select.selectedIndex < 0) select.add(new Option(value, value, false, true))
  }
  for (const button of $('reports').querySelectorAll('button')) {
    button.classList.toggle('active', button.title === file)
  }
}
$('clear-scope').onclick = () => setScope()

function selectFile(file) {
  showTab('chat')
  sidebar(false)
  setScope(file)
  $('question').focus()
}

async function loadReports() {
  reports = await request('/reports')
  const companies = new Map()
  const years = new Set()
  const groups = new Map()
  for (const report of reports) {
    const { company, stock_code, year } = report
    if (stock_code) companies.set(stock_code, company || stock_code)
    if (year) years.add(year)
    const group = company || stock_code || '其他年报'
    if (!groups.has(group)) groups.set(group, [])
    groups.get(group).push(report)
  }
  const sortedYears = [...years].sort()
  $('report-count').textContent = reports.length + ' 份'
  const coverage = [`${reports.length} 份年报`]
  if (companies.size) coverage.unshift(`${companies.size} 家上市公司`)
  if (sortedYears.length) {
    const first = sortedYears[0]
    const last = sortedYears.at(-1)
    coverage.push((first === last ? first : first + '–' + last) + ' 年')
  }
  $('coverage').textContent = coverage.join(' · ')
  $('company').replaceChildren(option('', '全部公司'), ...Array.from(companies, ([code, name]) => option(code, name)))
  $('year').replaceChildren(option('', '全部年份'), ...sortedYears.reverse().map(y => option(y, y + ' 年')))
  $('reports').replaceChildren()
  for (const [group, files] of groups) {
    const folder = document.createElement('details')
    folder.innerHTML = `<summary>${icon('folder')}<span>${esc(group)}</span>${icon('chevron-right')}</summary>`
    for (const report of files.sort((a, b) => b.year.localeCompare(a.year))) {
      const button = document.createElement('button')
      const title = report.company && report.year && /年报|年度报告/.test(report.filename)
        && !/半年|季度/.test(report.filename) && files.filter(f => f.year === report.year).length === 1
        ? report.year + ' 年年度报告' : report.filename
      button.innerHTML = `${icon('file-text')}<span>${esc(title)}</span>`
      button.title = report.filename
      button.onclick = () => selectFile(report.filename)
      folder.append(button)
    }
    $('reports').append(folder)
  }
}

function setPending(action) {
  // 一个请求只对应当前对话。生成时仍允许输入下一问、查看已有检索结果。
  pending = Boolean(action)
  $('new-chat').disabled = $('send').disabled = $('recent').inert = pending
  $('chat').inert = $('reports').inert = $('upload').disabled = action === 'loading'
}

function chatStatus(text, type = 'muted') {
  $('chat-status').hidden = !text
  $('chat-status').className = type
  $('chat-status').textContent = text
}

function selectChat(id) {
  conversationId = id
  // 标签页内只记住当前选择。对话正文和检索过程由服务端保存。
  history.replaceState({ conversationId }, '')
  renderRecent()
}

function renderRecent() {
  chatStatus(chats.length ? '' : '暂无对话')
  $('recent').replaceChildren()
  for (const { id, title } of chats) {
    const button = document.createElement('button')
    button.classList.toggle('active', id === conversationId)
    button.innerHTML = `${icon('message-square-text')}<span>${esc(title)}</span>`
    button.title = title
    button.onclick = () => openChat(id)
    $('recent').append(button)
  }
}

async function openChat(id) {
  if (pending) return
  setPending('loading')
  chatStatus('正在加载对话…')
  try {
    const thread = id ? await request(`/conversations/${encodeURIComponent(id)}`, { cache: 'no-store' }) : { turns: [] }
    chat = thread.turns
    selectChat(thread.id)
    sidebar(false)
    showTab('chat')
    const last = chat.at(-1)
    setScope(last?.filename || '', last?.stock_code || '', last?.year || '')
    $('question').value = ''
    $('question').style.height = ''
    renderChat()
  } catch (error) {
    chatStatus('对话加载失败，' + error.message, 'error')
    return
  } finally {
    setPending()
  }
  $('question').focus()
}
$('new-chat').onclick = () => openChat()

async function restoreChats() {
  setPending('loading')
  const reportsReady = loadReports().catch(() => { $('reports').textContent = '年报库加载失败，请刷新页面。' })
  try {
    chats = await request('/conversations', { cache: 'no-store' })
    renderRecent()
  } catch {
    chatStatus('对话列表加载失败，请刷新页面。', 'error')
    return
  } finally {
    // 先填充公司、年份选项，再恢复上一轮筛选。
    await reportsReady
    setPending()
  }
  const selected = chats.find(item => item.id === history.state?.conversationId) || chats[0]
  if (selected) await openChat(selected.id)
}
restoreChats()

function renderContent(container, text) {
  const lines = text.trim().split('\n')
  if (!lines[0].startsWith('|') || !/^\|[|:\s-]+\|$/.test(lines[1])) {
    container.textContent = text
    return
  }
  const table = document.createElement('table')
  for (const [i, line] of lines.entries()) {
    if (i === 1) continue
    const row = table.insertRow()
    for (const value of line.slice(1, -1).split('|')) {
      const cell = row.insertCell()
      cell.textContent = value.replaceAll('<br>', '\n')
    }
  }
  container.replaceChildren(table)
}

function showSource(item) {
  $('source-title').textContent = item.source
  renderContent($('source-text'), item.content)
  $('source-dialog').showModal()
}

// 仅将成组的「项目：金额」排成两列。保留原有标签、引用按钮和换行后的说明。
function metricRow(item) {
  const line = item.querySelector(':scope > p') || item
  const firstLine = document.createRange()
  firstLine.selectNodeContents(line)
  const br = line.querySelector(':scope > br')
  if (br) firstLine.setEndBefore(br)
  const text = firstLine.toString().trim().replace(/(?:\s*\[\d+\])+$/, '')
  const parts = text.split(/[：:]/)
  if (parts.length !== 2 || !parts[0] || parts[0].length > 30) return
  if (!/^(?:[￥¥$+-]?\d[\d,]*(?:\.\d+)?\s*(?:亿|万|千)?(?:元|股|%|％)?|未披露|未提供|不适用)$/.test(parts[1].trim())) return
  const separator = [...line.childNodes].find(node => /[：:]/.test(node.textContent))
  if (!separator) return
  const value = firstLine.cloneRange()
  if (separator.nodeType === Node.TEXT_NODE) {
    value.setStart(separator, separator.data.search(/[：:]/) + 1)
  } else if (/[：:]$/.test(separator.textContent)) {
    value.setStartAfter(separator)
  } else {
    return
  }
  return { line, firstLine, value, br }
}

function formatMetrics(body) {
  for (const list of body.querySelectorAll('ul')) {
    if (list.children.length < 2 || list.querySelector('ul, ol, pre, table, a, code')) continue
    const rows = [...list.children].map(metricRow)
    if (!rows.every(Boolean)) continue
    list.classList.add('metrics')
    for (const { line, firstLine, value, br } of rows) {
      const amount = document.createElement('span')
      amount.append(value.extractContents())
      const label = document.createElement('span')
      label.append(firstLine.extractContents())
      const pair = document.createElement('span')
      pair.className = 'metric-row'
      pair.append(label, amount)
      br?.remove()
      line.prepend(pair)
    }
  }
}

function renderSources(container, result) {
  const reports = new Map()
  const items = result.generation_error ? result.context_chunks : result.citations
  for (const { index } of items) {
    const source = result.context_chunks[index - 1]
    const parts = source.source.match(/^(.+) · (第 \d+ 页)$/)
    const name = parts?.[1] || ''
    if (!reports.has(name)) {
      const group = document.createElement('div')
      if (name) {
        const title = document.createElement('span')
        title.innerHTML = icon('file-text')
        title.append(name)
        group.append(title)
      }
      reports.set(name, group)
      container.append(group)
    }
    const button = document.createElement('button')
    button.textContent = `[${index}] ${parts?.[2] || source.source}`
    button.title = source.source
    button.setAttribute('aria-label', `[${index}] ${source.source}`)
    button.onclick = () => showSource(source)
    reports.get(name).append(button)
  }
}

function answerBlock(result, index, inTrace = false) {
  const block = document.createElement('article')
  block.className = 'answer'
  block.innerHTML = `<div class="answer-heading"><h2>${icon('book-open-text')}年报回答</h2></div>
    <div class="content"></div><div class="sources"></div>`
  const body = block.querySelector('.content')
  const sources = block.querySelector('.sources')
  if (result.generation_error) {
    body.classList.add('error')
    body.textContent = result.generation_error
  } else {
    body.classList.add('markdown')
    body.innerHTML = renderAnswerMarkdown(result.answer, result.context_chunks.length)
    formatMetrics(body)
    for (const link of body.querySelectorAll('button[data-source]')) {
      const source = result.context_chunks[Number(link.dataset.source) - 1]
      link.title = source.source
      link.onclick = () => showSource(source)
    }
  }
  renderSources(sources, result)
  if (!inTrace) {
    const link = document.createElement('button')
    link.className = 'trace-link'
    link.innerHTML = icon('workflow') + '查看检索过程' + icon('chevron-right')
    link.onclick = () => {
      showTab('trace')
      showTrace(index)
    }
    block.querySelector('.answer-heading').append(link)
  }
  return block
}

function renderChat() {
  const active = chat.length > 0
  $('chat').classList.toggle('active', active)
  $('question').rows = active ? 1 : 2
  $('welcome').hidden = $('examples').hidden = active
  $('messages').hidden = !active
  $('messages').replaceChildren()
  chat.forEach((turn, index) => {
    const question = document.createElement('div')
    question.className = 'origin'
    question.textContent = turn.question
    $('messages').append(question)
    if (turn.result) {
      $('messages').append(answerBlock(turn.result, index))
    } else {
      const status = document.createElement('p')
      status.className = turn.error ? 'error' : 'busy muted'
      status.textContent = turn.error || '正在检索年报并生成回答…'
      $('messages').append(status)
    }
  })
  // 长回答从本轮开头读起，短回答仍跟随到末尾。
  const messages = $('messages')
  const latest = messages.lastElementChild
  if (latest) {
    const question = latest.previousElementSibling
    const start = question.offsetHeight > messages.clientHeight / 2 ? latest : question
    messages.scrollTop = start.offsetTop - 20
  }
}

$('question').onkeydown = event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault()
    $('composer').requestSubmit()
  }
}
$('question').oninput = () => {
  $('question').style.height = 'auto'
  $('question').style.height = $('question').scrollHeight + 'px'
}
for (const example of $('examples').querySelectorAll('button')) {
  example.onclick = () => {
    setScope()
    $('question').value = example.querySelector('span').textContent
    $('question').focus()
  }
}

$('composer').onsubmit = async event => {
  event.preventDefault()
  const question = $('question').value.trim()
  if (!question || pending) return
  const turn = { question, filename, stock_code: $('company').value, year: $('year').value }
  chat.push(turn)
  setPending('sending')
  $('question').value = ''
  $('question').style.height = ''
  renderChat()
  try {
    turn.result = await request('/query/debug', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...turn, conversation_id: conversationId }),
    })
    const id = turn.result.conversation_id
    const summary = chats.find(item => item.id === id) || { id, title: question }
    chats = [summary, ...chats.filter(item => item.id !== id)]
    selectChat(id)
  } catch (error) {
    turn.error = error.message
    if (!$('question').value) $('question').value = question
  } finally {
    setPending()
    renderChat()
    if (!$('trace').hidden) showTrace(chat.length - 1)
  }
}

function showTrace(index) {
  const ready = chat.some(turn => turn.result)
  $('trace-empty').hidden = ready
  $('trace-results').hidden = !ready
  if (!ready) return
  $('turn').replaceChildren()
  chat.forEach((turn, i) => {
    if (turn.result) $('turn').add(option(i, turn.question))
  })
  $('turn').value = index
  if (!$('turn').value) $('turn').selectedIndex = $('turn').length - 1
  const result = chat[$('turn').value].result
  $('target').replaceChildren()
  for (const [i, target] of result.targets.entries()) {
    const { filename, stock_code, company_name, year } = target.filters
    const company = company_name || reports.find(report => report.stock_code === stock_code)?.company
    const title = filename || [company || stock_code, year].filter(Boolean).join(' · ') || '全部年报'
    $('target').add(option(i, title))
  }
  renderStage('vec_results')
}
$('turn').onchange = () => showTrace($('turn').value)
$('target').onchange = () => renderStage($('stages').querySelector('[aria-pressed=true]').dataset.stage)
for (const button of $('stages').querySelectorAll('button')) {
  button.onclick = () => renderStage(button.dataset.stage)
}

function renderStage(stage) {
  for (const button of $('stages').querySelectorAll('button')) {
    button.setAttribute('aria-pressed', button.dataset.stage === stage)
  }
  const index = Number($('turn').value)
  const result = chat[index].result
  const target = result.targets[$('target').value]
  const methods = {
    vec_results: 'BGE · PostgreSQL / pgvector · 平方 L2 距离越小越相关',
    bm25_results: 'jieba 分词 · BM25 分数越高越相关',
    rrf_results: '候选片段 · RRF = Σ 1 / (60 + 排名)',
    context_chunks: (result.reranked ? 'BGE 重排 · ' : '') + '指标匹配与报告期筛选后的完整上下文',
    answer: 'DashScope · qwen-plus',
  }
  $('method').textContent = methods[stage]
  $('target').hidden = !target?.[stage]
  if (target?.[stage] && target.search_query && target.search_query !== chat[index].question) {
    $('method').append(document.createElement('br'), `实际检索词 · ${target.search_query}`)
  }
  $('hits').replaceChildren()
  if (stage === 'answer') {
    $('hits').append(answerBlock(result, index, true))
    return
  }
  const rows = target?.[stage] || result[stage]
  if (!rows.length) $('hits').textContent = '该阶段没有匹配的片段。'
  for (const item of rows) {
    const score = item.vec_score ?? item.bm25_score ?? item.rrf_score
    const extra = stage === 'rrf_results' ? [
      item.rrf_score && `向量 #${item.vec_rank ?? '–'} · BM25 #${item.bm25_rank ?? '–'}`,
      item.lexical && '指标词命中',
      ...(item.table_matches || []).map(match => `表格匹配 · ${match}`),
    ].filter(Boolean).map(esc).join('<br>') : ''
    const detail = document.createElement('details')
    detail.open = stage === 'context_chunks' || item.rank === 1
    detail.innerHTML = `<summary>
      <span class="rank">#${item.rank ?? item.index}</span>
      <span class="hit-title">${esc(item.source)}</span>
      <span class="details-meta">${extra}</span>
      <span class="score">${item.rrf_score === 0 ? '补充' : score?.toFixed(4) ?? ''}</span>
      ${icon('chevron-right')}</summary><div class="content"></div>`
    renderContent(detail.querySelector('.content'), item.content)
    $('hits').append(detail)
  }
}

const dialog = $('upload-dialog')
let preview = null
let page = 1
let indexedFile = ''
let uploading = false
const pageSize = 10

function status(text, type = 'muted') {
  $('upload-status').className = type
  $('upload-status').textContent = text
}

function resetUpload() {
  preview = null
  indexedFile = ''
  $('pdf').value = ''
  $('online').checked = false
  $('find').value = ''
  $('chunk-type').value = ''
  $('preview').hidden = $('confirm').hidden = true
  $('drop-area').hidden = false
  $('index').textContent = '确认并向量化'
  $('upload-title').textContent = '上传年报'
  status('')
}

$('upload').onclick = () => dialog.showModal()
for (const button of document.querySelectorAll('[data-close]')) {
  button.onclick = () => button.closest('dialog').close()
}
$('replace').onclick = resetUpload
$('choose').onclick = () => $('pdf').click()
$('pdf').onchange = () => upload($('pdf').files[0])
$('choose').ondragover = event => {
  event.preventDefault()
  $('choose').classList.add('drag')
}
$('choose').ondragleave = () => $('choose').classList.remove('drag')
$('choose').ondrop = event => {
  event.preventDefault()
  $('choose').classList.remove('drag')
  upload(event.dataTransfer.files[0])
}

async function upload(file) {
  if (!file || uploading) return
  if (!/\.pdf$/i.test(file.name) || file.size > 50 * 1024 * 1024) {
    status('请选择不超过 50 MB 的 PDF 文件。', 'error')
    $('pdf').value = ''
    return
  }
  uploading = $('choose').disabled = $('online').disabled = true
  status(`正在解析 ${file.name} 并分块…`, 'busy')
  const form = new FormData()
  form.append('file', file)
  form.append('online', $('online').checked)
  try {
    preview = await request('/reports/preview', { method: 'POST', body: form })
    $('drop-area').hidden = true
    $('preview').hidden = $('confirm').hidden = false
    $('upload-title').textContent = '分块预览'
    $('file-title').textContent = preview.filename
    const tables = preview.chunks.filter(chunk => chunk.type === 'table').length
    $('stats').textContent = `${preview.parser} · ${preview.pages} 页 · ${preview.chunks.length} 个分块（正文 ${preview.chunks.length - tables} · 表格 ${tables}）`
    const known = reports.some(report => report.filename === preview.filename)
    const info = known ? '年报库中已有同名文件。同一份 PDF 的分块有变化时，确认后会更新索引。'
      : '正文按 500 字分块，重叠 50 字。每页识别出的每张表格单独保留为一块。'
    if (preview.review_pages.length) {
      const pages = preview.review_pages.slice(0, 8).join('、')
      const more = preview.review_pages.length > 8 ? '等' : ''
      status(`${info}第 ${pages} 页${more}有内容待复核。只有通过校验的内容会出现在预览中并用于入库。`, 'error')
    } else {
      status(info)
    }
    renderChunks(1)
  } catch (error) {
    status(error.message, 'error')
  } finally {
    uploading = $('choose').disabled = $('online').disabled = false
    $('pdf').value = ''
  }
}
function renderChunks(current) {
  page = current
  const type = $('chunk-type').value
  const term = $('find').value.trim().toLowerCase()
  const chunks = preview.chunks.filter(chunk =>
    (!type || chunk.type === type) && chunk.text.toLowerCase().includes(term))
  const total = Math.max(1, Math.ceil(chunks.length / pageSize))
  $('page').textContent = `${page} / ${total}`
  $('chunk-count').textContent = `共 ${chunks.length} 个分块`
  $('prev').disabled = page <= 1
  $('next').disabled = page >= total
  $('chunks').replaceChildren()
  const offset = (page - 1) * pageSize
  chunks.slice(offset, offset + pageSize).forEach((chunk, i) => {
    const detail = document.createElement('details')
    detail.open = i === 0
    detail.innerHTML = `<summary>
      <span class="rank">#${preview.chunks.indexOf(chunk) + 1}</span>
      <span class="hit-title">第 ${chunk.page} 页 · ${chunk.type === 'table' ? '表格' : '正文'}</span>
      <span class="details-meta">${chunk.text.length} 字</span>${icon('chevron-right')}
      </summary><div class="content"></div>`
    renderContent(detail.querySelector('.content'), chunk.text)
    $('chunks').append(detail)
  })
  if (!chunks.length) $('chunks').textContent = '没有匹配的分块。'
  $('chunks').scrollTop = 0
}
$('find').oninput = $('chunk-type').onchange = () => renderChunks(1)
$('prev').onclick = () => renderChunks(page - 1)
$('next').onclick = () => renderChunks(page + 1)

$('index').onclick = async () => {
  if (indexedFile) {
    dialog.close()
    selectFile(indexedFile)
    resetUpload()
    return
  }
  $('index').disabled = $('replace').disabled = true
  status('正在用 BGE 向量化并写入 PostgreSQL（pgvector）…', 'busy')
  try {
    const data = await request(`/reports/${preview.preview_id}/index`, { method: 'POST' })
    indexedFile = data.filename
    status(data.existing ? '该文件已在知识库中。' : `${data.count} 个分块已入库，可立即检索。`)
    $('index').textContent = '基于此年报提问'
    await loadReports()
  } catch (error) {
    status(error.message, 'error')
  } finally {
    $('index').disabled = $('replace').disabled = false
  }
}
