<script setup lang="ts">
import { onMounted, ref } from 'vue'

const isDark = ref(false)

function toggleTheme() {
  isDark.value = !isDark.value
  document.documentElement.setAttribute('data-theme', isDark.value ? 'dark' : 'light')
  localStorage.setItem('theme', isDark.value ? 'dark' : 'light')
}

onMounted(() => {
  const savedTheme = localStorage.getItem('theme')
  isDark.value = savedTheme === 'dark'
  document.documentElement.setAttribute('data-theme', isDark.value ? 'dark' : 'light')
})
</script>

<template>
  <nav class="flex w-full items-center justify-between border-b border-border bg-primary px-5 py-4 sm:px-8">
    <span class="text-lg font-semibold text-text">Signspeak-Lite</span>
    <button
      type="button"
      @click="toggleTheme"
      class="cursor-pointer rounded-lg border border-border px-3 py-2 text-sm text-text transition-colors hover:bg-hover"
      aria-label="Toggle theme"
    >
      {{ isDark ? 'Light mode' : 'Dark mode' }}
    </button>
  </nav>
</template>
