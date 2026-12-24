<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'

interface ExampleResponse {
  word: string
  frames: number[][][]
}

const props = defineProps<{ word: string; display: string }>()
const canvas = ref<HTMLCanvasElement | null>(null)
const frames = ref<number[][][]>([])
const currentFrame = ref(0)
const isLoading = ref(false)
const errorMessage = ref('')
const isPlaying = ref(true)
const slowMotion = ref(false)
const frameCount = computed(() => frames.value.length)
let playbackTimer: ReturnType<typeof setInterval> | null = null
let requestController: AbortController | null = null

const handConnections: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
]

function stopPlayback() {
  if (playbackTimer !== null) clearInterval(playbackTimer)
  playbackTimer = null
}

function startPlayback() {
  stopPlayback()
  if (!frames.value.length || !isPlaying.value) return
  playbackTimer = setInterval(() => {
    currentFrame.value = (currentFrame.value + 1) % frames.value.length
  }, slowMotion.value ? 140 : 55)
}

watch(() => props.word, async (word, _previous, onCleanup) => {
  requestController?.abort()
  const controller = new AbortController()
  requestController = controller
  onCleanup(() => controller.abort())
  stopPlayback()
  frames.value = []
  currentFrame.value = 0
  isLoading.value = true
  errorMessage.value = ''

  try {
    const apiUrl = import.meta.env.VITE_API_URL || 'https://signspeak-api.rithea.live'
    const response = await fetch(`${apiUrl}/examples/${encodeURIComponent(word)}`, { signal: controller.signal })
    if (!response.ok) throw new Error('Training example could not be loaded.')
    const payload = await response.json() as ExampleResponse
    frames.value = payload.frames
    isPlaying.value = true
    startPlayback()
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') return
    errorMessage.value = error instanceof Error ? error.message : 'Training example could not be loaded.'
  } finally {
    if (!controller.signal.aborted) isLoading.value = false
  }
}, { immediate: true })

function draw() {
  const element = canvas.value
  const frame = frames.value[currentFrame.value]
  if (!element || !frame) return

  const context = element.getContext('2d')
  if (!context) return
  const ratio = window.devicePixelRatio || 1
  const width = element.clientWidth
  const height = element.clientHeight
  if (!width || !height) return
  element.width = Math.round(width * ratio)
  element.height = Math.round(height * ratio)
  context.scale(ratio, ratio)
  context.clearRect(0, 0, width, height)

  const points = frame.map(([x = NaN, y = NaN]) => ({ x, y }))
  const valid = frames.value.flat().map(([x = NaN, y = NaN]) => ({ x, y })).filter(({ x, y }) => Number.isFinite(x) && Number.isFinite(y))
  if (!valid.length) return
  const minX = Math.min(...valid.map(point => point.x))
  const maxX = Math.max(...valid.map(point => point.x))
  const minY = Math.min(...valid.map(point => point.y))
  const maxY = Math.max(...valid.map(point => point.y))
  const spanX = Math.max(maxX - minX, 0.1)
  const spanY = Math.max(maxY - minY, 0.1)
  const scale = Math.min((width * 0.72) / spanX, (height * 0.72) / spanY)
  const centerX = (minX + maxX) / 2
  const centerY = (minY + maxY) / 2
  const screen = (index: number) => {
    const point = points[index]
    if (!point || !Number.isFinite(point.x) || !Number.isFinite(point.y)) return null
    return { x: width / 2 + (point.x - centerX) * scale, y: height / 2 + (point.y - centerY) * scale }
  }

  function strokeConnections(connections: Array<[number, number]>, color: string, lineWidth: number) {
    context!.beginPath()
    context!.strokeStyle = color
    context!.lineWidth = lineWidth
    context!.lineCap = 'round'
    context!.lineJoin = 'round'
    for (const [from, to] of connections) {
      const start = screen(from)
      const end = screen(to)
      if (!start || !end) continue
      context!.moveTo(start.x, start.y)
      context!.lineTo(end.x, end.y)
    }
    context!.stroke()
  }

  // Shoulders and a simple head outline provide body-relative context.
  strokeConnections([[22, 23], [21, 22], [21, 23], [24, 33], [33, 26], [26, 34], [34, 24], [29, 30], [31, 32]], '#64748b', 2)
  strokeConnections(handConnections, '#873c91', 3)

  for (let index = 0; index < 35; index++) {
    const point = screen(index)
    if (!point) continue
    context.beginPath()
    context.fillStyle = index < 21 ? '#873c91' : '#f59e0b'
    context.arc(point.x, point.y, index < 21 ? 2.8 : 2.2, 0, Math.PI * 2)
    context.fill()
  }

  context.font = '600 10px sans-serif'
  context.textAlign = 'left'
  context.textBaseline = 'middle'
  for (const [index, label] of [[4, 'T'], [8, 'I'], [12, 'M'], [16, 'R'], [20, 'P']] as const) {
    const point = screen(index)
    if (!point) continue
    context.lineWidth = 3
    context.strokeStyle = '#f5f2f7'
    context.strokeText(label, point.x + 4, point.y)
    context.fillStyle = '#211a24'
    context.fillText(label, point.x + 4, point.y)
  }
}

watch([frames, currentFrame], draw, { deep: true, flush: 'post' })
watch([isPlaying, slowMotion], startPlayback)

onMounted(() => window.addEventListener('resize', draw))
onBeforeUnmount(() => {
  stopPlayback()
  requestController?.abort()
  window.removeEventListener('resize', draw)
})
</script>

<template>
  <div class="overflow-hidden rounded-xl border border-border bg-[#f5f2f7]">
    <canvas ref="canvas" class="aspect-video w-full" :aria-label="`Animated landmark example for ${display}`" role="img" />
    <div class="flex items-center justify-between gap-3 border-t border-border px-3 py-2 text-xs text-text-sub">
      <span v-if="isLoading">Loading training example...</span>
      <span v-else-if="errorMessage" role="status">{{ errorMessage }}</span>
      <span v-else>Motion frame {{ currentFrame + 1 }} of {{ frameCount }} · {{ slowMotion ? 'Slow' : 'Normal' }} speed</span>
      <div v-if="frameCount" class="flex items-center gap-1.5">
        <button type="button" @click="currentFrame = 0; isPlaying = true" class="rounded-md border border-border px-2 py-1 text-text hover:bg-white">Replay</button>
        <button type="button" @click="slowMotion = !slowMotion" class="rounded-md border border-border px-2 py-1 text-text hover:bg-white">{{ slowMotion ? 'Normal' : 'Slow' }}</button>
        <button type="button" @click="isPlaying = !isPlaying" class="rounded-md border border-border px-2 py-1 text-text hover:bg-white">{{ isPlaying ? 'Pause' : 'Play' }}</button>
      </div>
    </div>
    <div class="flex flex-wrap gap-x-4 gap-y-1 border-t border-border px-3 py-2 text-[11px] text-text-sub">
      <span class="inline-flex items-center gap-1.5"><span class="h-2 w-2 rounded-full bg-[#873c91]"></span>Purple lines: hand and fingers</span>
      <span class="inline-flex items-center gap-1.5"><span class="h-2 w-2 rounded-full bg-[#64748b]"></span>Gray dots: face and shoulders</span>
      <span>T thumb · I index · M middle · R ring · P pinky</span>
    </div>
  </div>
</template>
