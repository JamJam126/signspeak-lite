<script setup lang="ts">
import NavBar from './components/NavBar.vue'
import WebcamPreview from './components/WebcamPreview.vue'
import ResultContainer from './components/ResultContainer.vue'
import { computed, ref } from 'vue'

type ModelId = 'logistic_regression' | 'svm' | 'ann'
interface ModelPrediction {
  label: string
  confidence: number
  alternatives: Array<{ label: string; confidence: number }>
  wordProbabilities: Array<{ label: string; confidence: number }>
}
interface Prediction extends ModelPrediction { svm: ModelPrediction; ann: ModelPrediction }
const prediction = ref<Prediction | null>(null)
const selectedWord = ref<string | null>('hello')
const learnWordsOpen = ref(false)
const videoLoadError = ref(false)
const probabilityModel = ref<{ id: ModelId; name: string } | null>(null)
const wordGuides = [
  { word: 'hello',    display: 'Hello', cue: 'Greet someone.', example: 'Hello!' },
  { word: 'bye',      display: 'Bye', cue: 'Say goodbye to someone.', example: 'Bye, see you later.' },
  { word: 'please',   display: 'Please', cue: 'Make a polite request.', example: 'Please.' },
  { word: 'thankyou', display: 'Thank you', cue: 'Thank someone.', example: 'Thank you!' },
  { word: 'yes',      display: 'Yes', cue: 'Answer a question positively.', example: 'Yes.' },
  { word: 'no',       display: 'No', cue: 'Answer a question negatively.', example: 'No.' },
  { word: 'where',    display: 'Where', cue: 'Ask where something is.', example: 'Where?' },
  { word: 'who',      display: 'Who', cue: 'Ask who someone is.', example: 'Who?' },
  { word: 'drink',    display: 'Drink', cue: 'Ask for a drink.', example: 'Drink.' },
  { word: 'food',     display: 'Food', cue: 'Ask about food.', example: 'Food.' },
  { word: 'hungry',   display: 'Hungry', cue: 'Tell someone you are hungry.', example: 'Hungry.' },
  { word: 'sick',     display: 'Sick', cue: 'Tell someone you feel sick.', example: 'Sick.' },
  { word: 'mom',      display: 'Mom', cue: 'Talk about your mother.', example: 'Mom.' },
  { word: 'dad',      display: 'Dad', cue: 'Talk about your father.', example: 'Dad.' },
  { word: 'happy',    display: 'Happy', cue: 'Show that you feel happy.', example: 'Happy.' },
  { word: 'sad',      display: 'Sad', cue: 'Show that you feel sad.', example: 'Sad.' },
  { word: 'like',     display: 'Like', cue: 'Say that you like something.', example: 'Like.' },
  { word: 'now',      display: 'Now', cue: 'Say that something is happening now.', example: 'Now.' },
  { word: 'later',    display: 'Later', cue: 'Say that you will do something later.', example: 'Later.' },
  { word: 'tomorrow', display: 'Tomorrow', cue: 'Talk about the next day.', example: 'Tomorrow.' },
]
const activeGuide = computed(() => wordGuides.find(({ word }) => word === selectedWord.value) ?? null)
const popSignExampleUrl = computed(() => activeGuide.value
  ? `https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/game/${activeGuide.value.word}/index.html`
  : '')
const popSignVideoUrl = computed(() => activeGuide.value ? `/examples/${activeGuide.value.word}.mp4` : '')
const models: Array<{ id: ModelId; name: string; status: string; available: boolean }> = [
  { id: 'logistic_regression', name: 'Logistic Regression', status: 'Baseline · 84.4%', available: true },
  { id: 'svm', name: 'Support Vector Machine', status: '84.3%', available: true },
  { id: 'ann', name: 'Artificial Neural Network', status: 'Final · 85.2%', available: true },
]

function openProbabilityBreakdown(model: { id: ModelId; name: string }) {
  probabilityModel.value = model
}

function closeProbabilityBreakdown() {
  probabilityModel.value = null
}

function getPredictionForModel(id: ModelId): ModelPrediction | null {
  if (!prediction.value) return null
  if (id === 'svm') return prediction.value.svm
  if (id === 'ann') return prediction.value.ann
  return prediction.value
}

const selectedWordProbabilities = computed(() => probabilityModel.value
  ? getPredictionForModel(probabilityModel.value.id)?.wordProbabilities ?? []
  : [])
const selectedModelPrediction = computed(() => probabilityModel.value
  ? getPredictionForModel(probabilityModel.value.id)
  : null)
</script>

<template>
  <NavBar />
  <main class="mx-auto w-full max-w-6xl px-5 py-8 sm:px-8">
    <header class="mb-7 flex justify-between">
      <div class="flex flex-col">
        <h1 class="text-2xl font-semibold tracking-tight sm:text-3xl">Sign Language Recognition</h1>
        <p class="mt-2 text-sm text-text-sub">Real-time recognition for a 20-word vocabulary.</p>
      </div>

      <button type="button" 
              @click="learnWordsOpen = true; videoLoadError = false" 
              class="h-fit rounded-lg border border-border bg-primary px-4 py-3 text-sm font-medium transition-colors hover:bg-hover focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent cursor-pointer"
      >
        Learn the 20 words
      </button>
    </header>

    <section class="grid grid-cols-1 items-stretch gap-5 lg:grid-cols-5" aria-label="Live sign recognition">
      <div class="min-w-0 lg:col-span-3">
        <h2 class="mb-3 text-sm font-medium">Live camera</h2>
        <WebcamPreview @prediction="prediction = $event" />
      </div>
      <div class="min-w-0 lg:col-span-2">
        <h2 class="mb-3 text-sm font-medium">Predicted sign (ANN, final model)</h2>
        <ResultContainer :prediction="prediction?.ann ?? null" />
      </div>
    </section>

    <section class="mt-2 pt-7" aria-labelledby="comparison-heading">
      <div class="mb-7">
        <h2 id="comparison-heading" class="text-lg font-semibold">Model comparison</h2>
        <p class="mt-1 text-sm text-text-sub">All three available models classify the same captured sign. Percentages are test accuracy on 4 signers the models never saw.</p>
      </div>
      
      <div class="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <article v-for="model in models" :key="model.name" class="rounded-xl border border-border bg-primary p-5">
          <div class="flex min-h-10 items-start justify-between gap-2">
            <h3 class="max-w-45 text-xs font-semibold uppercase leading-5 tracking-wide">{{ model.name }}</h3>
            <span class="shrink-0 rounded-full bg-hover px-2 py-1 text-[10px] text-text-sub">{{ model.status }}</span>
          </div>
          <div class="py-4 text-center">
            <p class="text-xs text-text-sub">Predicted sign</p>
            <p class="mt-1 text-2xl font-semibold tracking-wide text-accent">{{ model.id === 'svm' ? (prediction?.svm.label || '-') : model.id === 'ann' ? (prediction?.ann.label || '-') : prediction?.label || '-' }}</p>
          </div>
          <div class="mt-4 flex items-center justify-between text-xs">
            <span class="text-text-sub">{{ model.available ? 'Confidence' : 'Status' }}</span>
            <span class="font-medium">{{ model.id === 'svm' ? (prediction ? `${(prediction.svm.confidence * 100).toFixed(1)}%` : '-') : model.id === 'ann' ? (prediction ? `${(prediction.ann.confidence * 100).toFixed(1)}%` : '-') : (prediction ? `${(prediction.confidence * 100).toFixed(1)}%` : '-') }}</span>
          </div>
          <button type="button" @click="openProbabilityBreakdown(model)" :disabled="!prediction" class="mt-5 w-full rounded-lg border border-border px-3 py-2 text-xs font-medium text-text transition-colors hover:bg-hover focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-50 cursor-pointer">
            View this prediction’s word probabilities
          </button>
        </article>
      </div>
    </section>
  </main>

  <div v-if="probabilityModel" class="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-3 sm:p-6" @click.self="closeProbabilityBreakdown" @keydown.esc="closeProbabilityBreakdown">
    <section role="dialog" aria-modal="true" aria-labelledby="probability-title" class="flex max-h-[calc(100vh-1.5rem)] w-full max-w-xl flex-col overflow-hidden rounded-2xl border border-border bg-primary shadow-2xl sm:max-h-[calc(100vh-3rem)]">
      <div class="flex items-center justify-between gap-3 border-b border-border p-4 sm:px-6">
        <div>
          <h2 id="probability-title" class="text-lg font-semibold">{{ probabilityModel.name }} prediction</h2>
          <p class="mt-1 text-xs text-text-sub">Probability for each word in this captured sign.</p>
        </div>
        <button type="button" aria-label="Close word probabilities" @click="closeProbabilityBreakdown" class="rounded-lg px-3 py-2 text-text-sub hover:bg-hover cursor-pointer">Close</button>
      </div>
      <div class="overflow-y-auto p-4 sm:p-6">
        <div v-if="selectedModelPrediction" class="mb-4 rounded-lg bg-hover p-3 text-sm">
          Top prediction: <strong class="text-accent">{{ selectedModelPrediction.label }}</strong>
          <span class="ml-1 text-text-sub">{{ (selectedModelPrediction.confidence * 100).toFixed(1) }}%</span>
        </div>
        <ol class="space-y-3">
          <li v-for="item in selectedWordProbabilities" :key="item.label" class="grid grid-cols-[5.5rem_minmax(0,1fr)_3.5rem] items-center gap-3 text-sm">
            <span class="truncate font-medium">{{ item.label }}</span>
            <div class="h-2.5 overflow-hidden rounded-full bg-hover">
              <div class="h-full rounded-full bg-accent" :style="{ width: `${item.confidence * 100}%` }"></div>
            </div>
            <span class="text-right tabular-nums text-text-sub">{{ (item.confidence * 100).toFixed(1) }}%</span>
          </li>
        </ol>
      </div>
    </section>
  </div>

  <div v-if="learnWordsOpen" class="fixed inset-0 z-50 flex items-center justify-center bg-black/60" @click.self="learnWordsOpen = false" @keydown.esc="learnWordsOpen = false">
    <section role="dialog" aria-modal="true" aria-labelledby="learn-words-title" class="max-h-[calc(100vh-1.5rem)] w-full max-w-5xl overflow-hidden rounded-2xl border border-border bg-primary shadow-2xl sm:max-h-[calc(100vh-2rem)]">
      <div class="sm:py-4 sm:px-6 p-4 flex items-center justify-between gap-3 border-b border-b-border">
        <h2 id="learn-words-title" class="text-xl font-semibold">Learn the 20 words</h2>
        <button type="button" aria-label="Close word examples" @click="learnWordsOpen = false" class="rounded-lg px-3 py-2 text-text-sub cursor-pointer">Close</button>
      </div>
      <div class="grid grid-cols-[minmax(6rem,0.35fr)_minmax(0,1fr)] gap-3 sm:grid-cols-[220px_minmax(0,1fr)] sm:gap-5">
        <nav aria-label="Vocabulary words" class="scrollbar-hidden max-h-[70vh] overflow-y-auto border-r border-r-border">
          <button v-for="guide in wordGuides" :key="guide.word" type="button" @click="selectedWord = guide.word; videoLoadError = false" :aria-pressed="selectedWord === guide.word" class="w-full border px-3 py-3 text-left text-sm font-medium transition-colors hover:bg-hover focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent sm:px-3 sm:text-sm cursor-pointer" :class="selectedWord === guide.word ? 'border-border bg-hover text-text' : 'border-border text-text-sub'">
            {{ guide.display }}
          </button>
        </nav>
        <div v-if="activeGuide" class="min-w-0 pr-4">
          <h3 class="my-4 text-lg font-semibold sm:text-xl">{{ activeGuide.display }}</h3>
          <div class="overflow-hidden rounded-xl border border-border bg-black">
            <video v-if="!videoLoadError" :key="activeGuide.word" :src="popSignVideoUrl" :aria-label="`Real signer example for ${activeGuide.display}`" class="mx-auto max-h-[55vh] min-h-48 w-full object-contain" controls playsinline preload="metadata" @error="videoLoadError = true"></video>
            <div v-else class="bg-primary p-4 text-xs text-text-sub sm:text-sm">
              <p>This video's not downloaded yet.</p>
              <p class="mt-1">Run <code class="rounded bg-hover px-1">py ssl-web/web/scripts/download_popsign_examples.py</code> from the project folder.</p>
            </div>
          </div>
          <a :href="popSignExampleUrl" target="_blank" rel="noreferrer" class="mt-2 inline-block text-xs text-text-sub underline sm:text-sm">View all examples for this word</a>
        </div>
      </div>
    </section>
  </div>
</template>
