<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { useLandmarks, type LandmarkFrame } from '@/composables/useLandmarks'
import { API_URL } from '@/lib/api'

interface Prediction {
  label: string
  confidence: number
  alternatives: Array<{ label: string; confidence: number }>
  wordProbabilities: Array<{ label: string; confidence: number }>
  svm: {
    label: string
    confidence: number
    alternatives: Array<{ label: string; confidence: number }>
    wordProbabilities: Array<{ label: string; confidence: number }>
  }
  ann: {
    label: string
    confidence: number
    alternatives: Array<{ label: string; confidence: number }>
    wordProbabilities: Array<{ label: string; confidence: number }>
  }
}
interface TestVideo { filename: string; label: string }

const emit = defineEmits<{ prediction: [value: Prediction] }>()

const { isReady, startDetection, stopDetection, detectOnce, reset, dispose } = useLandmarks()
const videoElement = ref<HTMLVideoElement | null>(null)
const canvasElement = ref<HTMLCanvasElement | null>(null)
const uploadVideoElement = ref<HTMLVideoElement | null>(null)
const uploadCanvasElement = ref<HTMLCanvasElement | null>(null)
const stream = ref<MediaStream | null>(null)
const uploadedVideoUrl = ref('')
const uploadedVideoName = ref('')
const testVideos = ref<TestVideo[]>([])
const isCameraOn = ref(false)
const isLoading = ref(false)
const errorMessage = ref('')
const isRecording = ref(false)
const isPredicting = ref(false)
const isUploadProcessing = ref(false)
const captureFrames: LandmarkFrame[] = []
const videoOptions = computed(() => [
  ...testVideos.value.map((testVideo, index) => ({
    value: `test:${testVideo.filename}`,
    label: `Test clip ${index + 1} — ${testVideo.label}`,
  })),
])
const selectedVideoId = ref('')
let recordingStarted = 0
let captureTimeout: ReturnType<typeof setTimeout> | null = null
const SAMPLE_STEP = 1 / 15       // seconds of video between two analyzed frames
const MAX_VIDEO_SECONDS = 5      // only the start of a long upload is analyzed
const status = computed(() => isLoading.value ? 'Connecting...' : isPredicting.value ? 'Classifying sign...' : isUploadProcessing.value ? 'Analyzing video...' : isRecording.value ? 'Recording sign...' : isCameraOn.value ? (isReady.value ? 'Camera ready' : 'Camera is on') : 'Camera is off')

onMounted(() => { void loadTestVideos() })

async function loadTestVideos() {
  try {
    const response = await fetch(`${API_URL}/test-videos`)
    if (!response.ok) return
    const payload = await response.json() as { videos?: TestVideo[] }
    testVideos.value = payload.videos ?? []
  } catch {
    // Hosted example clips and local uploads remain available if the API is offline.
  }
}

function onLandmarkFrame(frame: LandmarkFrame) {
  if (!isRecording.value) return
  captureFrames.push(frame)
  if (captureFrames.length >= 8 && performance.now() - recordingStarted >= 2200) void predictSign()
}

async function submitPrediction() {
  if (isPredicting.value) return
  isRecording.value = false
  isUploadProcessing.value = false
  if (captureTimeout !== null) {
    clearTimeout(captureTimeout)
    captureTimeout = null
  }
  isPredicting.value = true
  try {
    if (captureFrames.length < 8) throw new Error('Your phone could not process the camera quickly enough. Hold it steady, close other apps, and try again.')
    const response = await fetch(`${API_URL}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ frames: captureFrames }),
    })
    const payload = await response.json()
    if (!response.ok) throw new Error(payload.detail || 'Prediction service returned an error.')
    emit('prediction', payload as Prediction)
  } catch (error) {
    errorMessage.value = error instanceof Error ? error.message : 'Unable to classify this sign.'
  } finally {
    captureFrames.length = 0
    isPredicting.value = false
  }
}

function predictSign() {
  if (!isRecording.value || isPredicting.value) return
  void submitPrediction()
}

function seekTo(video: HTMLVideoElement, time: number) {
  return new Promise<void>((resolve) => {
    video.addEventListener('seeked', () => resolve(), { once: true })
    video.currentTime = time
  })
}

function finishUploadedCapture() {
  if (!isUploadProcessing.value) return
  isUploadProcessing.value = false
  if (captureFrames.length < 8) {
    const sampledFrames = captureFrames.length
    captureFrames.length = 0
    errorMessage.value = `Only ${sampledFrames} video frames were sampled. Try a longer clip.`
    return
  }
  void submitPrediction()
}

function chooseVideo(event: Event) {
  const input = event.target as HTMLInputElement
  const file = input.files?.[0]
  if (!file) return
  errorMessage.value = ''
  if (!file.type.startsWith('video/')) {
    errorMessage.value = 'Choose a video file to analyze.'
    input.value = ''
    return
  }
  if (file.size > 100 * 1024 * 1024) {
    errorMessage.value = 'Choose a video smaller than 100 MB.'
    input.value = ''
    return
  }
  if (uploadedVideoUrl.value.startsWith('blob:')) URL.revokeObjectURL(uploadedVideoUrl.value)
  uploadedVideoUrl.value = URL.createObjectURL(file)
  uploadedVideoName.value = file.name
  selectedVideoId.value = ''
  input.value = ''
  captureFrames.length = 0
}

function chooseAvailableVideo() {
  const [kind, value] = selectedVideoId.value.split(':', 2)
  const testVideo = kind === 'test' ? testVideos.value.find(({ filename }) => filename === value) : undefined
  if (!testVideo) return
  if (uploadedVideoUrl.value.startsWith('blob:')) URL.revokeObjectURL(uploadedVideoUrl.value)
  uploadedVideoUrl.value = `${API_URL}/test-videos/${encodeURIComponent(testVideo.filename)}`
  uploadedVideoName.value = testVideo.label
  captureFrames.length = 0
  errorMessage.value = ''
}

async function analyzeUploadedVideo() {
  if (!uploadedVideoUrl.value || isUploadProcessing.value || isPredicting.value || isCameraOn.value) return
  const video = uploadVideoElement.value
  const canvas = uploadCanvasElement.value
  if (!video || !canvas) return
  errorMessage.value = ''
  captureFrames.length = 0
  isLoading.value = true
  try {
    await reset()
    if (video.readyState < HTMLMediaElement.HAVE_METADATA) {
      await new Promise<void>((resolve, reject) => {
        video.addEventListener('loadedmetadata', () => resolve(), { once: true })
        video.addEventListener('error', () => reject(new Error('The selected video could not be opened.')), { once: true })
      })
    }
    video.pause()
    isLoading.value = false
    isUploadProcessing.value = true

    // Step through the video instead of playing it, so every run looks at exactly the same frames.
    const end = Math.min(video.duration, MAX_VIDEO_SECONDS)
    for (let i = 0; i * SAMPLE_STEP < end; i++) {
      const time = i * SAMPLE_STEP
      await seekTo(video, time)
      const frame = detectOnce(video, canvas, Math.round(time * 1000))
      if (frame) captureFrames.push(frame)
    }
    finishUploadedCapture()
  } catch (error) {
    isUploadProcessing.value = false
    captureFrames.length = 0
    errorMessage.value = error instanceof Error ? error.message : 'Unable to analyze this video.'
  } finally {
    isLoading.value = false
  }
}

function startCapture() {
  if (!isCameraOn.value || !isReady.value || isRecording.value || isPredicting.value || isUploadProcessing.value) return
  errorMessage.value = ''
  captureFrames.length = 0
  recordingStarted = performance.now()
  isRecording.value = true
  captureTimeout = setTimeout(() => { void predictSign() }, 8000)
}

async function startCamera() {
  if (isLoading.value || isCameraOn.value || isUploadProcessing.value) return
  errorMessage.value = ''
  isLoading.value = true
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('Camera access is not available.')
    const mediaStream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' }, audio: false })
    stream.value = mediaStream
    const video = videoElement.value
    const canvas = canvasElement.value
    if (!video || !canvas) throw new Error('Camera preview is unavailable.')
    video.srcObject = mediaStream
    await video.play()
    await reset()     // the video analysis used its own timestamps, so start MediaPipe fresh
    startDetection(video, canvas, onLandmarkFrame)
    isCameraOn.value = true
  } catch (error) {
    console.error('Camera startup error:', error)
    errorMessage.value = error instanceof DOMException && error.name === 'NotAllowedError'
      ? 'Camera permission was denied. Allow access in your browser settings and try again.'
      : 'Unable to start the camera. Check your camera connection and browser permissions.'
    stopCamera()
  } finally {
    isLoading.value = false
  }
}

function stopCamera() {
  isRecording.value = false
  if (captureTimeout !== null) {
    clearTimeout(captureTimeout)
    captureTimeout = null
  }
  captureFrames.length = 0
  stopDetection()
  stream.value?.getTracks().forEach(track => track.stop())
  stream.value = null
  isCameraOn.value = false
  if (videoElement.value) { videoElement.value.pause(); videoElement.value.srcObject = null }
  const canvas = canvasElement.value
  const context = canvas?.getContext('2d')
  if (canvas && context) context.clearRect(0, 0, canvas.width, canvas.height)
}

onUnmounted(() => {
  stopCamera()
  if (uploadedVideoUrl.value.startsWith('blob:')) URL.revokeObjectURL(uploadedVideoUrl.value)
  dispose()
})
</script>

<template>
  <div class="overflow-hidden rounded-xl border border-border bg-primary">
    <div class="relative aspect-video w-full overflow-hidden bg-hover">
      <video ref="videoElement" autoplay playsinline muted :class="['h-full w-full scale-x-[-1] object-cover', { hidden: !isCameraOn }]" />
      <canvas ref="canvasElement" class="pointer-events-none absolute inset-0 h-full w-full" />

      <div v-if="!isCameraOn" class="absolute inset-0 flex flex-col items-center justify-center gap-2 text-center text-text-sub">
        <svg class="text-accent" xmlns="http://www.w3.org/2000/svg" width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3z"/><circle cx="12" cy="13" r="3"/></svg>
        <p class="text-sm">Camera preview will appear here</p>
      </div>

      <div v-if="isCameraOn" class="absolute left-3 top-3 rounded-full bg-black/60 px-3 py-1.5 text-xs text-white">{{ isReady ? 'Live · landmarks ready' : 'Live' }}</div>
    </div>

    <div class="flex flex-wrap items-center justify-between gap-3 p-4">
      <span class="text-sm text-text-sub">{{ status }}</span>
      <div class="flex gap-2">
        <button v-if="isCameraOn" type="button" @click="startCapture" :disabled="!isReady || isRecording || isPredicting || isUploadProcessing" class="cursor-pointer rounded-lg bg-accent px-4 py-2.5 text-sm font-medium text-on-accent transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50">
          {{ isRecording ? 'Recording...' : isPredicting ? 'Predicting...' : 'Capture sign' }}
        </button>
        <button type="button" @click="isCameraOn ? stopCamera() : startCamera()" :disabled="isLoading || isPredicting || isUploadProcessing" class="cursor-pointer rounded-lg border border-border px-4 py-2.5 text-sm font-medium text-text transition-colors hover:bg-hover disabled:cursor-wait disabled:opacity-50">
          {{ isLoading ? 'Connecting...' : isCameraOn ? 'Stop camera' : 'Start camera' }}
        </button>
      </div>
    </div>
    <div class="border-t border-border p-4">
      <div class="flex flex-wrap items-center gap-3">
        <label for="sign-video-upload" class="cursor-pointer rounded-lg border border-border px-4 py-2.5 text-sm font-medium text-text transition-colors hover:bg-hover">
          Choose video
        </label>
        <input id="sign-video-upload" type="file" accept="video/*" class="sr-only" :disabled="isUploadProcessing || isPredicting" @change="chooseVideo" />
        <span class="min-w-0 flex-1 truncate text-xs text-text-sub">{{ uploadedVideoName || 'Upload a short clip with one sign.' }}</span>
        <button type="button" @click="analyzeUploadedVideo" :disabled="!uploadedVideoUrl || isCameraOn || isLoading || isPredicting || isUploadProcessing" class="cursor-pointer rounded-lg bg-accent px-4 py-2.5 text-sm font-medium text-on-accent transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50">
          {{ isUploadProcessing ? 'Analyzing...' : 'Analyze video' }}
        </button>
      </div>
      <div class="mt-3 flex flex-wrap items-center gap-3">
        <label for="sample-video-select" class="text-xs font-medium text-text-sub">Or choose a test clip:</label>
        <select id="sample-video-select" v-model="selectedVideoId" :disabled="testVideos.length === 0 || isUploadProcessing || isPredicting" @change="chooseAvailableVideo" class="min-w-40 flex-1 rounded-lg border border-border bg-primary px-3 py-2 text-sm text-text focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:opacity-50">
          <option value="">{{ testVideos.length ? 'Select a test clip' : 'No downloaded test clips found' }}</option>
          <option v-for="option in videoOptions" :key="option.value" :value="option.value">{{ option.label }}</option>
        </select>
      </div>
      <video v-if="uploadedVideoUrl" :key="uploadedVideoUrl" ref="uploadVideoElement" :src="uploadedVideoUrl" crossorigin="anonymous" controls playsinline preload="metadata" class="mt-3 max-h-64 w-full rounded-lg bg-black" />
      <canvas ref="uploadCanvasElement" class="hidden" />
    </div>
    <p v-if="errorMessage" role="alert" class="px-4 pb-4 text-sm text-error">{{ errorMessage }}</p>
  </div>
</template>
