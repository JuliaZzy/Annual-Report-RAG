import MarkdownIt from './vendor/markdown-it.esm.min.mjs'

const markdown = new MarkdownIt({ html: false, breaks: true })
const rules = markdown.renderer.rules

// 中文常见的「**注：**该项」和「按**“合并”**口径」在标点旁没有空格。
// 在配对前调整两个星号的边界，保留代码、链接和原文里的空白。
markdown.inline.ruler2.before('balance_pairs', 'chinese_strong', ({ tokens, delimiters }) => {
  for (let i = 0; i < delimiters.length; i++) {
    const first = delimiters[i]
    if (first.length !== 2 || tokens[first.token].content !== '*') continue
    const second = delimiters[++i]
    const before = tokens[first.token - 1]?.content || ''
    const after = tokens[second.token + 1]?.content || ''
    if (/[：，。；！？）”》】%％]$/.test(before) && /^[\p{Script=Han}\d]/u.test(after)) first.close = second.close = true
    if (/\p{Script=Han}$/u.test(before) && /^[（“《【]/.test(after)) first.open = second.open = true
  }
})

// 回答来自模型和上传的文档，禁止原始 HTML 和自动加载外部图片。
markdown.validateLink = url => /^https?:\/\//i.test(url)
rules.image = (tokens, i) => markdown.utils.escapeHtml(tokens[i].content)
rules.link_open = (tokens, i, options, env, renderer) => {
  env.inLink = true
  tokens[i].attrSet('target', '_blank')
  tokens[i].attrSet('rel', 'noopener noreferrer')
  return renderer.renderToken(tokens, i, options)
}
rules.link_close = (tokens, i, options, env) => {
  env.inLink = false
  return '</a>'
}

rules.table_open = () => '<div class="answer-table"><table>'
rules.table_close = () => '</table></div>\n'

// 只在已转义的普通文本中识别引用，跳过代码、链接及其属性。
const renderText = rules.text
rules.text = (tokens, i, options, env) => {
  const text = renderText(tokens, i).replace(/&lt;br\s*\/?&gt;/gi, '<br>')
  if (env.inLink) return text
  return text.replace(/\[(\d+)\]/g, (label, index) => {
    if (Number(index) < 1 || Number(index) > env.sourceCount) return label
    return `<button type="button" data-source="${index}">${label}</button>`
  })
}

export function renderAnswerMarkdown(text, sourceCount = 0) {
  return markdown.render(text, { sourceCount })
}
