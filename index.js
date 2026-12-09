/**
 * Qwen ASR provider for the Harness speech-to-text seam.
 *
 * The built-in recognizer is SenseVoiceSmall, whose language list is fixed at
 * `auto/zh/en/yue/ja/ko`: Russian cannot be selected there, because the hint is
 * part of the model rather than of the configuration. This plugin registers a
 * second recognizer — `qwen-audio-3.0-asr-flash` on the Qwen Token Plan — under
 * the same `ctx.speechToText` seam, so the existing microphone button, the
 * language menu and the "Русский" option all keep working unchanged.
 *
 * Three properties of the upstream API shape the code:
 *
 * - It is not an OpenAI-compatible route. The model is reached through
 *   DashScope's `multimodal-generation/generation`, with the audio inline as a
 *   `data:` URI and the container format in `parameters.format`.
 * - `parameters.language_hints` is a list of at most four codes, and it is only a
 *   hint: recognition still runs multilingually. An empty list means "detect".
 * - The response carries sentence and word timings but no inference timing, so
 *   `inferenceSeconds` is measured here rather than reported by the service.
 *
 * Audio is validated before it leaves the process: the browser already sends
 * canonical 16 kHz mono PCM16, and the upstream limit is five minutes.
 */

export const name = 'stt-qwen-asr'
export const inject = ['speechToText']

/** Languages this provider advertises. The first entry is automatic detection. */
const LANGUAGES = ['auto', 'ru', 'en', 'zh', 'uk', 'de', 'fr', 'es', 'it', 'pt', 'ja', 'ko']

/** Upstream rejects recordings longer than this, so refuse them before uploading. */
const MAX_AUDIO_SECONDS = 300

/** Byte length of the canonical WAV header this plugin accepts. */
const WAV_HEADER_BYTES = 44

/** Read a number only when the upstream actually sent one; everything else is treated as absent. */
const num = (value) => (typeof value === 'number' && Number.isFinite(value) ? value : undefined)
const str = (value) => (typeof value === 'string' ? value : undefined)

/**
 * Read the upstream envelope without assuming which fields are present: a
 * successful body carries `output.text`, and a failed one carries `code` or
 * nothing at all. Nothing here throws on an unexpected shape — a body the
 * plugin cannot read is a failed transcription, not a crashed Host.
 * @param body - parsed JSON response.
 * @returns the text, the billed duration and the diagnostic code when present.
 */
export function readResponse(body) {
  const root = body !== null && typeof body === 'object' ? body : {}
  const output = root.output !== null && typeof root.output === 'object' ? root.output : {}
  const sentence = output.sentence
  const parts = Array.isArray(sentence) ? sentence : sentence ? [sentence] : []
  const fromSentences = parts.map((part) => str(part?.text) ?? '').join('')
  return {
    text: str(output.text) ?? fromSentences,
    audioSeconds: num(root.usage?.duration),
    code: str(root.code),
    message: str(root.message),
  }
}

/**
 * Read the duration of a canonical 16 kHz mono PCM16 WAV, rejecting anything the
 * upstream would silently misread (another sample rate, stereo, truncated data).
 * @param audio - decoded recording bytes.
 * @returns duration in seconds.
 * @throws Error with a caller-presentable message when the bytes are not accepted.
 */
export function readWaveSeconds(audio) {
  if (audio.byteLength < WAV_HEADER_BYTES) throw new Error('Запись пуста или повреждена')
  const view = new DataView(audio.buffer, audio.byteOffset, audio.byteLength)
  const ascii = (at) => String.fromCharCode(...audio.subarray(at, at + 4))
  if (ascii(0) !== 'RIFF' || ascii(8) !== 'WAVE' || ascii(12) !== 'fmt ') {
    throw new Error('Запись должна быть в формате WAV')
  }
  const format = view.getUint16(20, true)
  const channels = view.getUint16(22, true)
  const sampleRate = view.getUint32(24, true)
  const bitsPerSample = view.getUint16(34, true)
  if (format !== 1 || channels !== 1 || bitsPerSample !== 16) {
    throw new Error('Запись должна быть моно PCM16 без сжатия')
  }
  if (sampleRate !== 16000) throw new Error(`Запись должна быть 16 кГц, а не ${sampleRate} Гц`)
  const dataBytes = audio.byteLength - WAV_HEADER_BYTES
  const seconds = dataBytes / (sampleRate * channels * (bitsPerSample / 8))
  if (seconds > MAX_AUDIO_SECONDS) {
    throw new Error(`Запись длиной ${Math.round(seconds)} с превышает лимит в ${MAX_AUDIO_SECONDS / 60} минут`)
  }
  return seconds
}

/** Strip the leading BOM and surrounding whitespace the model sometimes emits. */
function cleanTranscript(text) {
  return text.replace(/^\uFEFF/, '').replace(/\s+/g, ' ').trim()
}

/**
 * Map an upstream failure onto a message a person can act on. The service tends
 * to answer with `{ error: {} }` or a bare status, so the status is the
 * dependable signal and is kept in the text.
 * @param status - HTTP status code.
 * @param body - parsed error body, when it parsed at all.
 * @returns a short Russian explanation naming the likely cause.
 */
function describeFailure(status, body) {
  const code = body?.code ?? ''
  const reason = body?.message ?? ''
  if (status === 401 || status === 403) {
    return 'Ключ Qwen Token Plan не принят (HTTP ' + status + '). Проверьте ключ в настройках DSH.'
  }
  if (status === 429 || code.includes('Throttling')) {
    return 'Qwen Token Plan временно ограничивает запросы. Попробуйте ещё раз через минуту.'
  }
  if (status === 400) {
    return 'Сервис отклонил аудио' + (reason ? `: ${reason}` : '') + '. Попробуйте записать ещё раз.'
  }
  if (status >= 500) return `Сервис распознавания недоступен (HTTP ${status}). Попробуйте позже.`
  return `Распознавание не удалось${reason ? `: ${reason}` : ` (HTTP ${status})`}`
}

/**
 * Build the recognizer. Kept separate from `apply` so a test can exercise the
 * HTTP call, the transcript parsing and the cancellation path without a Host.
 * @param options - already validated configuration.
 * @returns a `SpeechProvider`-shaped object plus its dispose hook.
 */
export function createProvider({
  config,
  resolveApiKey,
  now = () => performance.now(),
  fetch = globalThis.fetch,
}) {
  const controllers = new Set()
  const lifetime = new AbortController()

  async function transcribe(input, signal) {
    const audioSeconds = readWaveSeconds(input.audio)
    const combined = AbortSignal.any([signal, lifetime.signal])
    combined.throwIfAborted()

    const apiKey = await resolveApiKey()
    if (!apiKey) {
      throw new Error(
        `Нет ключа Qwen Token Plan: задайте ${config.apiKeyEnv} в настройках DSH или в окружении`,
      )
    }
    combined.throwIfAborted()

    // Wire cancellation before the request is built: an abort that lands between
    // the two would otherwise leave the fetch running with no listener to stop it.
    const controller = new AbortController()
    const onAbort = () => controller.abort(combined.reason)
    combined.addEventListener('abort', onAbort, { once: true })
    if (combined.aborted) onAbort()
    controllers.add(controller)
    const started = now()
    try {
      const parameters = { format: 'wav', sample_rate: 16000 }
      if (input.language !== 'auto') parameters.language_hints = [input.language]

      const response = await fetch(`${config.baseURL}/api/v1/services/aigc/multimodal-generation/generation`, {
        method: 'POST',
        headers: {
          authorization: `Bearer ${apiKey}`,
          'content-type': 'application/json',
        },
        body: JSON.stringify({
          model: config.model,
          input: {
            messages: [
              {
                role: 'user',
                content: [
                  {
                    type: 'input_audio',
                    input_audio: { data: `data:audio/wav;base64,${Buffer.from(input.audio).toString('base64')}` },
                  },
                ],
              },
            ],
          },
          parameters,
        }),
        signal: controller.signal,
      })

      const raw = await response.text()
      let parsed
      try {
        parsed = raw.length === 0 ? {} : JSON.parse(raw)
      } catch {
        parsed = {}
      }
      if (!response.ok) throw new Error(describeFailure(response.status, parsed))

      const body = readResponse(parsed)
      if (body.code !== undefined) throw new Error(describeFailure(response.status, body))

      return {
        text: cleanTranscript(body.text),
        audioSeconds: body.audioSeconds ?? audioSeconds,
        inferenceSeconds: (now() - started) / 1000,
      }
    } catch (error) {
      if (combined.aborted) throw combined.reason ?? error
      throw error
    } finally {
      combined.removeEventListener('abort', onAbort)
      controllers.delete(controller)
    }
  }

  return {
    provider: {
      info: {
        id: config.providerId,
        name: config.displayName,
        location: 'cloud',
        languages: LANGUAGES,
      },
      transcribe,
    },
    async dispose() {
      lifetime.abort(new Error('Qwen ASR provider disposed'))
      await Promise.allSettled([...controllers].map((controller) => controller.abort()))
    },
  }
}

/** Defaults for every configurable field; the profile may override any of them. */
export const DEFAULTS = Object.freeze({
  providerId: 'qwen-asr-cloud',
  displayName: 'Qwen ASR · внешняя модель (облако)',
  baseURL: 'https://token-plan.maas.qwencloudapi.com',
  model: 'qwen-audio-3.0-asr-flash',
  apiKeyEnv: 'QWEN_TOKEN_PLAN_API_KEY',
})

/** Reference names are shell identifiers; anything else cannot name a stored credential. */
const CREDENTIAL_REF = /^[A-Za-z_][A-Za-z0-9_]*$/

/**
 * Validate deployment-varying choices at activation, so a typo fails at startup
 * rather than in the middle of a recording.
 * @param input - raw config object from the loader.
 * @returns the complete configuration.
 * @throws Error naming the offending field.
 */
export function resolveConfig(input = {}) {
  const config = { ...DEFAULTS }
  for (const [key, value] of Object.entries(input ?? {})) {
    if (value !== undefined && value !== null) config[key] = value
  }
  for (const key of ['providerId', 'displayName', 'model']) {
    if (typeof config[key] !== 'string' || config[key].length === 0) throw new Error(`dsh-stt-qwen-asr: ${key} must be a non-empty string`)
  }
  if (typeof config.baseURL !== 'string' || !/^https?:\/\/[^\s]+$/u.test(config.baseURL)) {
    throw new Error('dsh-stt-qwen-asr: baseURL must be an http(s) origin')
  }
  if (typeof config.apiKeyEnv !== 'string' || !CREDENTIAL_REF.test(config.apiKeyEnv)) {
    throw new Error('dsh-stt-qwen-asr: apiKeyEnv must be a credential reference such as QWEN_TOKEN_PLAN_API_KEY')
  }
  return Object.freeze(config)
}

/**
 * Resolve the API key the way the credential seam does: the stored record first,
 * then the process environment. Re-resolved per recording, so a key changed in
 * DSH settings reaches the next one without a restart.
 * @param ctx - Host context carrying `credentials`.
 * @param ref - credential reference name from configuration.
 * @returns the key, or an empty string when nothing is configured.
 */
function credentialReader(ctx, ref) {
  return async () => {
    const credentials = ctx.get('credentials')
    if (credentials !== undefined) {
      const resolved = await credentials.resolve(ref)
      if (resolved?.value) return resolved.value
    }
    const ambient = process.env[ref]
    return typeof ambient === 'string' && ambient.length > 0 ? ambient : ''
  }
}

/**
 * Register the recognizer with the speech seam.
 * @param ctx - Host context.
 * @param rawConfig - configuration from the profile entry.
 */
export function apply(ctx, rawConfig) {
  const config = resolveConfig(rawConfig)
  const { provider, dispose } = createProvider({
    config,
    resolveApiKey: credentialReader(ctx, config.apiKeyEnv),
  })

  ctx.effect(() => {
    const unregister = ctx.speechToText.register(provider)
    return async () => {
      await unregister()
      await dispose()
    }
  })
}
