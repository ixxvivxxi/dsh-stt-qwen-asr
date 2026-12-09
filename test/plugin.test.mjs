/**
 * The plugin, driven the way the speech seam drives it.
 *
 * Two layers: the pure parts (WAV validation, transcript cleanup, failure
 * messages) against fixtures, and the real provider against the live Token Plan
 * API — the second only when a key is configured, because a mocked HTTP call
 * proves the shape of the code and not that Qwen understands Russian.
 *
 *     node --test test/                       # from the plugin directory
 *     LIVE_STT=1 node --test test/            # include the live-API cases
 */

import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { execFileSync } from 'node:child_process'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, it } from 'node:test'

import { createProvider, readResponse, readWaveSeconds, resolveConfig } from '../index.js'

const here = path.dirname(fileURLToPath(import.meta.url))

/** Configuration the tests run under, as the profile would supply it. */
const config = resolveConfig({
  providerId: 'qwen-asr-cloud',
  displayName: 'Qwen ASR',
  baseURL: 'https://token-plan.maas.qwencloudapi.com',
  model: 'qwen-audio-3.0-asr-flash',
  apiKeyEnv: 'QWEN_TOKEN_PLAN_API_KEY',
})

/** Build a canonical 16 kHz mono PCM16 WAV of `seconds` of silence. */
function wav(seconds, { sampleRate = 16000, channels = 1, bits = 16 } = {}) {
  const frames = Math.round(seconds * sampleRate)
  const dataBytes = frames * channels * (bits / 8)
  const buffer = Buffer.alloc(44 + dataBytes)
  buffer.write('RIFF', 0, 'ascii')
  buffer.writeUInt32LE(buffer.length - 8, 4)
  buffer.write('WAVE', 8, 'ascii')
  buffer.write('fmt ', 12, 'ascii')
  buffer.writeUInt32LE(16, 16)
  buffer.writeUInt16LE(1, 20)
  buffer.writeUInt16LE(channels, 22)
  buffer.writeUInt32LE(sampleRate, 24)
  buffer.writeUInt32LE(sampleRate * channels * (bits / 8), 28)
  buffer.writeUInt16LE(channels * (bits / 8), 32)
  buffer.writeUInt16LE(bits, 34)
  buffer.write('data', 36, 'ascii')
  buffer.writeUInt32LE(dataBytes, 40)
  return new Uint8Array(buffer)
}

/** A fetch stand-in that records the request and answers with one canned body. */
function fakeFetch(response) {
  const calls = []
  const impl = async (url, init) => {
    calls.push({ url, init, body: JSON.parse(init.body) })
    return response(calls.length)
  }
  impl.calls = calls
  return impl
}

const jsonResponse = (status, body) => async () => ({
  ok: status >= 200 && status < 300,
  status,
  text: async () => JSON.stringify(body),
})

describe('resolveConfig', () => {
  it('fills every default', () => {
    const config = resolveConfig()
    assert.equal(config.providerId, 'qwen-asr-cloud')
    assert.equal(config.model, 'qwen-audio-3.0-asr-flash')
    assert.equal(config.apiKeyEnv, 'QWEN_TOKEN_PLAN_API_KEY')
  })

  it('names the offending field instead of starting with a broken route', () => {
    assert.throws(() => resolveConfig({ baseURL: 'not a url' }), /baseURL/)
    assert.throws(() => resolveConfig({ apiKeyEnv: 'not-a-ref' }), /apiKeyEnv/)
    assert.throws(() => resolveConfig({ providerId: '' }), /providerId/)
  })
})

describe('readResponse', () => {
  it('reads text from output.text', () => {
    assert.equal(readResponse({ output: { text: 'привет' }, usage: { duration: 3 } }).text, 'привет')
    assert.equal(readResponse({ output: { text: 'привет' }, usage: { duration: 3 } }).audioSeconds, 3)
  })

  it('joins the sentence array when output.text is absent', () => {
    assert.equal(readResponse({ output: { sentence: [{ text: 'привет' }, { text: ' мир' }] } }).text, 'привет мир')
  })

  it('survives a body of an unexpected shape', () => {
    for (const body of [null, 42, {}, { output: null }, { output: { text: 7 } }]) {
      assert.equal(typeof readResponse(body).text, 'string')
    }
  })

  it('exposes the diagnostic code of a failure body', () => {
    assert.equal(readResponse({ code: 'InvalidParameter', message: 'bad audio' }).code, 'InvalidParameter')
  })
})

describe('readWaveSeconds', () => {
  it('reads the duration of a canonical recording', () => {
    assert.equal(readWaveSeconds(wav(1.5)), 1.5)
  })

  it('rejects bytes that are not a WAV at all', () => {
    assert.throws(() => readWaveSeconds(new Uint8Array(10)), /пуста/)
    assert.throws(() => readWaveSeconds(new Uint8Array(64)), /формате WAV/)
  })

  it('rejects a recording that is not 16 kHz mono PCM16', () => {
    assert.throws(() => readWaveSeconds(wav(1, { sampleRate: 44100 })), /16 кГц/)
    assert.throws(() => readWaveSeconds(wav(1, { channels: 2 })), /моно PCM16/)
    assert.throws(() => readWaveSeconds(wav(1, { bits: 8 })), /моно PCM16/)
  })

  it('rejects a recording longer than the upstream five minutes', () => {
    assert.throws(() => readWaveSeconds(wav(301)), /превышает лимит/)
  })
})

describe('createProvider', () => {
  const providerOf = (options) => createProvider({ config, resolveApiKey: async () => 'sk-sp-test', ...options })

  it('advertises the languages the menu needs, including Russian', () => {
    const { provider } = providerOf({})
    assert.equal(provider.info.location, 'cloud')
    for (const language of ['auto', 'ru', 'en', 'zh']) assert.ok(provider.info.languages.includes(language), language)
    // The language the SenseVoice provider cannot offer is the whole point of this plugin.
    assert.equal(provider.info.id, 'qwen-asr-cloud')
  })

  it('posts inline audio to the DashScope route with the language hint', async () => {
    const fetch = fakeFetch(jsonResponse(200, { output: { text: '  привет, мир ' }, usage: { duration: 1.5 } }))
    const { provider } = providerOf({ fetch })

    const result = await provider.transcribe({ audio: wav(1.5), language: 'ru' }, new AbortController().signal)

    const [call] = fetch.calls
    assert.equal(call.url, 'https://token-plan.maas.qwencloudapi.com/api/v1/services/aigc/multimodal-generation/generation')
    assert.equal(call.init.headers.authorization, 'Bearer sk-sp-test')
    assert.equal(call.body.model, 'qwen-audio-3.0-asr-flash')
    assert.equal(call.body.parameters.format, 'wav')
    assert.deepEqual(call.body.parameters.language_hints, ['ru'])
    assert.match(call.body.input.messages[0].content[0].input_audio.data, /^data:audio\/wav;base64,/)
    assert.equal(result.text, 'привет, мир')
    assert.equal(result.audioSeconds, 1.5)
    assert.ok(result.inferenceSeconds >= 0)
  })

  it('omits the language hint for automatic detection', async () => {
    const fetch = fakeFetch(jsonResponse(200, { output: { text: 'ok' } }))
    const { provider } = providerOf({ fetch })
    await provider.transcribe({ audio: wav(1), language: 'auto' }, new AbortController().signal)
    assert.equal(fetch.calls[0].body.parameters.language_hints, undefined)
  })

  it('falls back to the sentence text when output.text is absent', async () => {
    const fetch = fakeFetch(
      jsonResponse(200, { output: { sentence: [{ text: 'привет' }, { text: ' мир' }] }, usage: { duration: 2 } }),
    )
    const { provider } = providerOf({ fetch })
    const result = await provider.transcribe({ audio: wav(2), language: 'ru' }, new AbortController().signal)
    assert.equal(result.text, 'привет мир')
  })

  it('returns an empty transcript when the model heard nothing', async () => {
    const fetch = fakeFetch(jsonResponse(200, { output: { text: '   ' } }))
    const { provider } = providerOf({ fetch })
    const result = await provider.transcribe({ audio: wav(1), language: 'ru' }, new AbortController().signal)
    assert.equal(result.text, '')
  })

  it('explains a rejected key instead of surfacing a raw 401', async () => {
    const fetch = fakeFetch(jsonResponse(401, { error: {} }))
    const { provider } = providerOf({ fetch })
    await assert.rejects(provider.transcribe({ audio: wav(1), language: 'ru' }, new AbortController().signal), /Ключ Qwen Token Plan/)
  })

  it('explains throttling', async () => {
    const fetch = fakeFetch(jsonResponse(429, { code: 'Throttling' }))
    const { provider } = providerOf({ fetch })
    await assert.rejects(provider.transcribe({ audio: wav(1), language: 'ru' }, new AbortController().signal), /ограничивает запросы/)
  })

  it('refuses to upload without a key, and says which variable to set', async () => {
    const fetch = fakeFetch(jsonResponse(200, { output: { text: 'never' } }))
    const { provider } = providerOf({ fetch, resolveApiKey: async () => '' })
    await assert.rejects(
      provider.transcribe({ audio: wav(1), language: 'ru' }, new AbortController().signal),
      /QWEN_TOKEN_PLAN_API_KEY/,
    )
    assert.equal(fetch.calls.length, 0, 'no request may leave without a key')
  })

  it('does not reach the network when the recording is cancelled during key lookup', async () => {
    let release
    const gate = new Promise((resolve) => {
      release = resolve
    })
    const fetch = fakeFetch(jsonResponse(200, { output: { text: 'should not happen' } }))
    const { provider } = providerOf({ fetch, resolveApiKey: async () => { await gate; return 'sk-sp-test' } })
    const controller = new AbortController()
    const pending = provider.transcribe({ audio: wav(1), language: 'ru' }, controller.signal)
    // Cancel while the key is still being resolved, before any request exists.
    controller.abort(new Error('cancelled during key lookup'))
    release()
    await assert.rejects(pending, /cancelled during key lookup/)
    assert.equal(fetch.calls.length, 0, 'an aborted recording must not reach the network')
  })

  it('honours caller cancellation', async () => {
    const fetch = async (url, init) => {
      await new Promise((resolve, reject) => {
        init.signal.addEventListener('abort', () => reject(init.signal.reason), { once: true })
      })
    }
    const { provider } = providerOf({ fetch })
    const controller = new AbortController()
    const pending = provider.transcribe({ audio: wav(1), language: 'ru' }, controller.signal)
    controller.abort(new Error('cancelled by caller'))
    await assert.rejects(pending, /cancelled by caller/)
  })
})

/** Read the key the way the running Host would, for the live cases. */
function liveKey() {
  if (process.env.QWEN_TOKEN_PLAN_API_KEY) return process.env.QWEN_TOKEN_PLAN_API_KEY
  try {
    const text = readFileSync(path.join(process.env.HOME ?? '', '.dsh', '.credentials.yaml'), 'utf8')
    const match = text.match(/QWEN_TOKEN_PLAN_API_KEY:\s*(\S+)/)
    return match?.[1] ?? ''
  } catch {
    return ''
  }
}

/** A Russian recording from the fixtures, downmixed to canonical form. */
function russianAudio() {
  const source = path.join(here, 'fixtures', 'ru.ogg')
  const target = path.join(here, 'fixtures', 'ru16k.wav')
  execFileSync('ffmpeg', ['-hide_banner', '-loglevel', 'error', '-i', source, '-t', '12', '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le', '-y', target])
  return new Uint8Array(readFileSync(target))
}

const key = liveKey()
const live = process.env.LIVE_STT === '1' && key !== ''

describe('live Token Plan', { skip: live ? false : 'set LIVE_STT=1 (and a key) to run' }, () => {
  it('transcribes Russian speech end to end', async () => {
    const { provider, dispose } = createProvider({ config, resolveApiKey: async () => key })
    try {
      const result = await provider.transcribe({ audio: russianAudio(), language: 'ru' }, AbortSignal.timeout(120000))
      const cyrillic = (result.text.match(/[\u0400-\u04FF]/g) ?? []).length
      assert.ok(cyrillic > 20, `expected Russian text, got: ${result.text}`)
      assert.ok(result.audioSeconds > 0)
    } finally {
      await dispose()
    }
  })
})