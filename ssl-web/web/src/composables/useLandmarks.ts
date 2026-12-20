
import { ref, shallowRef } from 'vue'
import {
  FilesetResolver,
  HolisticLandmarker,
} from '@mediapipe/tasks-vision'

interface Landmark {
  x: number
  y: number
  z: number
}

interface SelectedLandmark extends Landmark {
  group: 'hand' | 'pose' | 'face'
  index: number
}

export interface LandmarkFrame {
  leftHand: Array<[number, number] | null>
  rightHand: Array<[number, number] | null>
  pose: Array<[number, number] | null>
  face: Array<[number, number] | null>
  width: number
  height: number
}

const FACE_INDICES = [
  10, 1, 152, 33, 263, 61, 291, 13, 14, 234, 454,
]

const POSE_INDICES = [0, 11, 12]

const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task'

const WASM_URL =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm'

export function useLandmarks() {
  const isReady = ref(false)
  const errorMessage = ref('')

  const selectedLandmarks = shallowRef<SelectedLandmark[]>([])

  let landmarker: HolisticLandmarker | null = null
  let inferenceCanvas: HTMLCanvasElement | null = null
  let inferenceContext: CanvasRenderingContext2D | null = null
  let animationId: number | null = null
  let lastVideoTime = -1

  async function initialize() {
    if (landmarker) return

    try {
      errorMessage.value = ''

      const vision = await FilesetResolver.forVisionTasks(WASM_URL)

      landmarker = await HolisticLandmarker.createFromOptions(
        vision,
        {
          baseOptions: {
            modelAssetPath: MODEL_URL,
          },
          runningMode: 'VIDEO',
          minFaceDetectionConfidence: 0.5,
          minPoseDetectionConfidence: 0.5,
          minHandLandmarksConfidence: 0.5,
          outputFaceBlendshapes: false,
          outputPoseSegmentationMasks: false,
        },
      )

      isReady.value = true
      console.log('MediaPipe Holistic Landmarker initialized!')
    } catch (error) {
      console.error('MediaPipe initialization error:', error)
      errorMessage.value = 'Unable to initialize landmark detection.'
      throw error
    }
  }


const HAND_CONNECTIONS: [number, number][] = [
  // Thumb
  [0, 1], [1, 2], [2, 3], [3, 4],

  // Index finger
  [0, 5], [5, 6], [6, 7], [7, 8],

  // Middle finger
  [5, 9], [9, 10], [10, 11], [11, 12],

  // Ring finger
  [9, 13], [13, 14], [14, 15], [15, 16],

  // Pinky
  [13, 17], [17, 18], [18, 19], [19, 20],

  // Palm
  [0, 17],
]

const POSE_CONNECTIONS: [number, number][] = [
  [11, 12],
]

const FACE_CONNECTIONS: [number, number][] = [
  [10, 1],
  [1, 152],
  [33, 10],
  [10, 263],
  [234, 1],
  [1, 454],
  [61, 13],
  [13, 14],
  [14, 291],
  [291, 61],
]

function drawLandmarks(
  canvas: HTMLCanvasElement,
  points: SelectedLandmark[],
) {
  const context = canvas.getContext('2d')

  if (context === null) {
    return
  }

  const ctx: CanvasRenderingContext2D = context

  const colors = {
    hand: '#A855F7',
    pose: '#22C55E',
    face: '#F59E0B',
  }

  ctx.clearRect(0, 0, canvas.width, canvas.height)

  function drawConnections(
    group: SelectedLandmark['group'],
    connections: [number, number][],
  ) {
    const groupPoints = new Map(
      points
        .filter((point) => point.group === group)
        .map((point) => [point.index, point]),
    )

    ctx.beginPath()
    ctx.strokeStyle = colors[group]
    ctx.lineWidth = group === 'hand' ? 3 : 2
    ctx.lineCap = 'round'
    ctx.lineJoin = 'round'

    for (const [startIndex, endIndex] of connections) {
      const start = groupPoints.get(startIndex)
      const end = groupPoints.get(endIndex)

      if (!start || !end) continue

      ctx.moveTo(
        (1 - start.x) * canvas.width,
        start.y * canvas.height,
      )

      ctx.lineTo(
        (1 - end.x) * canvas.width,
        end.y * canvas.height,
      )
    }

    ctx.stroke()
  }

  // Draw connections
  drawConnections('hand', HAND_CONNECTIONS)
  drawConnections('pose', POSE_CONNECTIONS)
  drawConnections('face', FACE_CONNECTIONS)

  // Draw landmark dots
  for (const point of points) {
    const x = (1 - point.x) * canvas.width
    const y = point.y * canvas.height

    context.beginPath()
    context.arc(x, y, 5, 0, Math.PI * 2)

    context.fillStyle = colors[point.group]
    context.fill()

    context.lineWidth = 1.5
    context.strokeStyle = '#FFFFFF'
    context.stroke()
  }
}

  function isValidLandmark(
    point: Landmark | undefined,
  ): point is Landmark {
    return (
      point !== undefined &&
      Number.isFinite(point.x) &&
      Number.isFinite(point.y) &&
      Number.isFinite(point.z)
    )
  }

  function detectOnce(
    video: HTMLVideoElement,
    canvas: HTMLCanvasElement,
    timestamp = performance.now(),
  ): LandmarkFrame | null {
    if (!landmarker || video.readyState < 2) return null

    // Match the canvas dimensions to the actual video.
    if (
      canvas.width !== video.videoWidth ||
      canvas.height !== video.videoHeight
    ) {
      canvas.width = video.videoWidth
      canvas.height = video.videoHeight
    }

    const scale = Math.min(1, 640 / video.videoWidth)
    const inferenceWidth = Math.max(1, Math.round(video.videoWidth * scale))
    const inferenceHeight = Math.max(1, Math.round(video.videoHeight * scale))
    if (!inferenceCanvas) {
      inferenceCanvas = document.createElement('canvas')
      inferenceContext = inferenceCanvas.getContext('2d')
    }
    if (inferenceCanvas.width !== inferenceWidth || inferenceCanvas.height !== inferenceHeight) {
      inferenceCanvas.width = inferenceWidth
      inferenceCanvas.height = inferenceHeight
    }
    inferenceContext?.drawImage(video, 0, 0, inferenceWidth, inferenceHeight)
    if (!inferenceContext) return null

    const result = landmarker.detectForVideo(
      inferenceCanvas,
      timestamp,
    )

    // Choose the right hand when both are detected,
    // otherwise use the available hand.
    const hand = result.rightHandLandmarks?.[0]
      ?? result.leftHandLandmarks?.[0]

    const pose = result.poseLandmarks?.[0]
    const face = result.faceLandmarks?.[0]

    const asPoints = (landmarks: typeof hand, indices?: number[]): Array<[number, number] | null> => {
      if (!landmarks) return Array.from({ length: indices?.length ?? 21 }, () => null)
      const selected = indices ? indices.map(index => landmarks[index]) : landmarks
      return selected.map(point => point && Number.isFinite(point.x) && Number.isFinite(point.y)
        ? [point.x, point.y] as [number, number]
        : null)
    }

    const frame: LandmarkFrame = {
      leftHand: asPoints(result.leftHandLandmarks?.[0]),
      rightHand: asPoints(result.rightHandLandmarks?.[0]),
      pose: asPoints(pose, POSE_INDICES),
      face: asPoints(face, FACE_INDICES),
      width: inferenceWidth,
      height: inferenceHeight,
    }

    const points: SelectedLandmark[] = []

    if (hand) {
      points.push(
        ...hand.map((point, index) => ({
          x: point.x,
          y: point.y,
          z: point.z,
          group: 'hand' as const,
          index,
        })),
      )
    }

    if (pose) {
      for (const index of POSE_INDICES) {
        const point = pose[index]

        if (isValidLandmark(point)) {
          points.push({
            x: point.x,
            y: point.y,
            z: point.z,
            group: 'pose',
            index,
          })
        }
      }
    }

    if (face) {
      for (const index of FACE_INDICES) {
        const point = face[index]

        if (isValidLandmark(point)) {
          points.push({
            x: point.x,
            y: point.y,
            z: point.z,
            group: 'face',
            index,
          })
        }
      }
    }

    selectedLandmarks.value = points

    drawLandmarks(canvas, points)

    return frame
  }

  function detectFrame(
    video: HTMLVideoElement,
    canvas: HTMLCanvasElement,
    onFrame?: (frame: LandmarkFrame) => void,
  ) {
    if (video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime
      const frame = detectOnce(video, canvas)
      if (frame) onFrame?.(frame)
    }

    animationId = requestAnimationFrame(() =>
      detectFrame(video, canvas, onFrame),
    )
  }

  function startDetection(
    video: HTMLVideoElement,
    canvas: HTMLCanvasElement,
    onFrame?: (frame: LandmarkFrame) => void,
  ) {
    stopDetection()
    lastVideoTime = -1

    detectFrame(video, canvas, onFrame)
  }

  function stopDetection() {
    if (animationId !== null) {
      cancelAnimationFrame(animationId)
      animationId = null
    }

    selectedLandmarks.value = []
  }

  function dispose() {
    stopDetection()
    landmarker?.close()
    landmarker = null
    isReady.value = false
  }

  async function reset() {
    dispose()
    await initialize()
  }

  return {
    isReady,
    errorMessage,
    selectedLandmarks,
    initialize,
    startDetection,
    stopDetection,
    detectOnce,
    reset,
    dispose,
  }
}
