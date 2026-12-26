import { spawn, spawnSync } from 'node:child_process'
import { existsSync, readFileSync } from 'node:fs'
import { setTimeout as delay } from 'node:timers/promises'

const python = process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python'
const port = '8010'
const url = `http://127.0.0.1:${port}`

if (!existsSync(python)) {
  console.error('找不到项目虚拟环境 .venv，请先创建环境并安装 requirements.txt。')
  process.exit(1)
}

const envFile = existsSync('.env') ? readFileSync('.env', 'utf8') : ''
if (!process.env.RAG_DATABASE_URL && !/^[ \t]*(?:export[ \t]+)?RAG_DATABASE_URL[ \t]*=[ \t]*[^\s#]+/m.test(envFile)) {
  const db = spawnSync('docker', ['compose', 'up', '-d', '--wait', 'postgres'], { stdio: 'inherit' })
  if (db.status !== 0) {
    console.error('数据库启动失败，请检查 Docker、.env 和 RAG_DB_PORT。')
    process.exit(1)
  }
}

const server = spawn(python, [
  '-m', 'uvicorn', 'src_langchain.serve:app', '--host', '127.0.0.1', '--port', port,
  '--reload', '--reload-dir', 'src_langchain',
], { stdio: 'inherit' })

const startup = new AbortController()
server.on('exit', code => {
  startup.abort()
  process.exitCode = code ?? 0
})
server.on('error', error => {
  startup.abort()
  console.error(error.message)
  process.exitCode = 1
})
for (const signal of ['SIGINT', 'SIGTERM']) {
  process.once(signal, () => {
    startup.abort()
    server.kill(signal)
  })
}

while (!startup.signal.aborted) {
  const response = await fetch(url + '/health', { signal: AbortSignal.timeout(1000) }).catch(() => null)
  if (response?.ok && !startup.signal.aborted) {
    console.log('年报问答已就绪，打开 ' + url)
    spawn(python, ['-m', 'webbrowser', url], { stdio: 'ignore' })
    break
  }
  await delay(300)
}
