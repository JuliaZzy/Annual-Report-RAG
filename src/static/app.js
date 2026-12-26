const $ = id => document.getElementById(id)
const icon = name => `<svg aria-hidden="true"><use href="/static/icons.svg#${name}"/></svg>`
const esc = value => String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')
const option = (value, label) => new Option(label, value)

async function request(url, options) {
  const response = await fetch(url, options)
  const data = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : `请求失败 (${response.status})`)
  return data
}

const chats = []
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

function setScope(file = '') {
  filename = file
  $('scope').hidden = !file
  $('filename').textContent = file
  $('filters').hidden = !!file
  $('company').value = ''
  $('year').value = ''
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
      const title = report.company && report.year && files.filter(f => f.year === report.year).length === 1
        ? report.year + ' 年年度报告' : report.filename
      button.innerHTML = `${icon('file-text')}<span>${esc(title)}</span>`
      button.title = report.filename
      button.onclick = () => selectFile(report.filename)
      folder.append(button)
    }
    $('reports').append(folder)
  }
}
loadReports().catch(() => { $('reports').textContent = '年报库加载失败，请刷新页面。' })

function openChat(thread) {
  chat = thread
  sidebar(false)
  showTab('chat')
  setScope()
  $('question').value = ''
  renderChat()
  $('question').focus()
}
$('new-chat').onclick = () => openChat([])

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

function answerBlock(result, index, inTrace = false) {
  const block = document.createElement('article')
  block.className = 'answer'
  block.innerHTML = `<h2>${icon('book-open-text')}年报回答</h2><div class="content"></div><div class="sources"></div>`
  const body = block.querySelector('.content')
  const sources = block.querySelector('.sources')
  const text = result.answer || result.generation_error || ''
  if (result.generation_error) body.classList.add('error')
  for (const part of text.split(/(\[\d+\])/g)) {
    const source = result.context_chunks[Number(part.slice(1, -1)) - 1]
    if (!source || !/^\[\d+\]$/.test(part)) {
      body.append(part)
      continue
    }
    const link = document.createElement('button')
    link.textContent = part
    link.onclick = () => showSource(source)
    body.append(link)
  }
  for (const citation of result.citations) {
    const button = document.createElement('button')
    button.textContent = citation.source
    button.onclick = () => showSource(result.context_chunks[citation.index - 1])
    sources.append(button)
  }
  if (result.generation_error) {
    for (const source of result.context_chunks) {
      const button = document.createElement('button')
      button.textContent = source.source
      button.onclick = () => showSource(source)
      sources.append(button)
    }
  }
  if (!inTrace) {
    const link = document.createElement('button')
    link.className = 'trace-link'
    link.innerHTML = icon('workflow') + '查看检索过程' + icon('chevron-right')
    link.onclick = () => {
      showTab('trace')
      showTrace(index)
    }
    block.append(link)
  }
  return block
}

function renderChat() {
  const active = chat.length > 0
  $('chat').classList.toggle('active', active)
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
  $('messages').scrollTop = $('messages').scrollHeight
  $('recent').replaceChildren()
  for (const thread of chats) {
    const button = document.createElement('button')
    button.classList.toggle('active', thread === chat)
    button.innerHTML = `${icon('message-square-text')}<span>${esc(thread[0].question)}</span>`
    button.onclick = () => openChat(thread)
    $('recent').append(button)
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
  const history = chat.filter(turn => turn.result?.answer).slice(-4)
    .map(turn => ({ question: turn.question, answer: turn.result.answer }))
  const turn = { question }
  if (!chat.length) chats.unshift(chat)
  chat.push(turn)
  pending = $('send').disabled = true
  $('question').value = ''
  $('question').style.height = ''
  renderChat()
  try {
    turn.result = await request('/query/debug', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question, history, filename, stock_code: $('company').value, year: $('year').value,
      }),
    })
  } catch (error) {
    turn.error = error.message
  } finally {
    pending = $('send').disabled = false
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
    const { filename, stock_code, year } = target.filters
    const company = reports.find(report => report.stock_code === stock_code)?.company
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
    vec_results: 'BGE · FAISS · 平方 L2 距离越小越相关',
    bm25_results: 'jieba 分词 · BM25 分数越高越相关',
    rrf_results: 'RRF = Σ 1 / (60 + 排名)',
    context_chunks: (result.reranked ? 'BGE 重排 · ' : '') + '指标匹配与报告期筛选后的完整上下文',
    answer: 'DashScope · qwen-plus',
  }
  $('method').textContent = methods[stage]
  $('target').hidden = !target[stage]
  $('hits').replaceChildren()
  if (stage === 'answer') {
    $('hits').append(answerBlock(result, index, true))
    return
  }
  const rows = target[stage] || result[stage]
  if (!rows.length) $('hits').textContent = '该阶段没有匹配的片段。'
  for (const item of rows) {
    const score = item.vec_score ?? item.bm25_score ?? item.rrf_score
    const extra = stage === 'rrf_results'
      ? `向量 #${item.vec_rank ?? '–'} · BM25 #${item.bm25_rank ?? '–'}` : ''
    const detail = document.createElement('details')
    detail.open = stage === 'context_chunks' || item.rank === 1
    detail.innerHTML = `<summary>
      <span class="rank">#${item.rank ?? item.index}</span>
      <span class="hit-title">${esc(item.source)}</span>
      <span class="details-meta">${extra}</span>
      <span class="score">${score?.toFixed(4) ?? ''}</span>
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
  uploading = $('choose').disabled = true
  status(`正在解析 ${file.name} 并分块…`, 'busy')
  const form = new FormData()
  form.append('file', file)
  try {
    preview = await request('/reports/preview', { method: 'POST', body: form })
    $('drop-area').hidden = true
    $('preview').hidden = $('confirm').hidden = false
    $('upload-title').textContent = '分块预览'
    $('file-title').textContent = preview.filename
    const tables = preview.chunks.filter(chunk => chunk.type === 'table').length
    $('stats').textContent = `${preview.parser} · ${preview.pages} 页 · ${preview.chunks.length} 个分块（正文 ${preview.chunks.length - tables} · 表格 ${tables}）`
    const known = reports.some(report => report.filename === preview.filename)
    status(known ? '年报库中已有同名文件。确认后将用本次分块更新这份年报。'
      : '正文按 500 字分块，重叠 50 字。表格按解析结果保留。')
    renderChunks(1)
  } catch (error) {
    status(error.message, 'error')
  } finally {
    uploading = $('choose').disabled = false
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
  status('正在用 BGE 向量化并写入 FAISS…', 'busy')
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
