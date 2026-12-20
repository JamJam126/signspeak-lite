<script setup lang="ts">
interface Prediction {
  label: string
  confidence: number
  alternatives: Array<{ label: string; confidence: number }>
}

defineProps<{ prediction: Prediction | null }>()
</script>

<template>
  <div class="flex min-h-70 flex-col rounded-xl border border-border bg-primary p-5 sm:min-h-87.5">
    <div class="flex items-center justify-between gap-3">
      <span class="text-xs font-medium uppercase tracking-wide text-text-sub">Predicted sign</span>
      <span class="rounded-full bg-hover px-2.5 py-1 text-xs text-text-sub">{{ prediction ? 'Neural Network' : 'Ready' }}</span>
    </div>
    <div class="flex flex-1 flex-col items-center justify-center py-7 text-center">
      <template v-if="prediction">
        <p class="text-4xl font-semibold tracking-wide">{{ prediction.label }}</p>
        <p class="mt-2 text-sm text-text-sub">Recognition complete</p>
      </template>
      <template v-else>
        <p class="text-lg font-medium">Ready to recognize</p>
        <p class="mt-2 max-w-xs text-sm text-text-sub">Start the camera, then capture a sign for about two seconds.</p>
      </template>
    </div>
    <div class="flex items-center justify-between border-t border-border pt-4 text-sm">
      <span class="text-text-sub">Confidence</span>
      <span class="font-medium">{{ prediction ? `${(prediction.confidence * 100).toFixed(1)}%` : '-' }}</span>
    </div>
  </div>
</template>
